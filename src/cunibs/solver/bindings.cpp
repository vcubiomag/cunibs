#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <array>
#include <concepts>
#include <cstdint>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

#include "amg/coarsen.hpp"
#include "amg/solver.hpp"
#include "amg/vcycle.hpp"
#include "coil/coil.hpp"
#include "fem/fem.hpp"

namespace nb = nanobind;

template <>
struct nanobind::detail::dtype_traits<__half> {
    static constexpr dlpack::dtype value{static_cast<std::uint8_t>(dlpack::dtype_code::Float), 16,
                                         1};
    static constexpr auto name = const_name("float16");
};

// Device arrays reach CUDA as raw pointers, so every one must be C-contiguous. A fixed trailing
// extent is part of the type, so nanobind rejects a wrong shape before the call is made.
template <typename T, nb::ssize_t... Shape>
using Dev = nb::ndarray<T, nb::shape<Shape...>, nb::c_contig, nb::device::cuda>;

// An argument the call only reads. Its data is const, so it cannot be handed to a pointer a
// kernel writes through.
template <typename A>
struct ReadOnly;
template <typename T, typename... Rest>
struct ReadOnly<nb::ndarray<T, Rest...>> {
    using type = nb::ndarray<const T, Rest...>;
};
template <typename A>
using In = typename ReadOnly<A>::type;

using f64_1d = Dev<double, -1>;
using f64_2d = Dev<double, -1, -1>;
using f16_1d = Dev<__half, -1>;
using f16_2d = Dev<__half, -1, -1>;
using f32_1d = Dev<float, -1>;
using f32_2d = Dev<float, -1, -1>;
using f32_3d = Dev<float, -1, -1, -1>;
using i32_1d = Dev<int32_t, -1>;
using u8_1d = Dev<uint8_t, -1>;
using i8_1d = Dev<int8_t, -1>;
using u32_1d = Dev<uint32_t, -1>;
using Rows3d = Dev<double, -1, 3>;
using Rows3f = Dev<float, -1, 3>;
using Rows4f = Dev<float, -1, 4>;
using Rows4i = Dev<int32_t, -1, 4>;
using Tets = Rows4i;
using Tris = Dev<int32_t, -1, 3>;
using TetGradd = Dev<double, -1, 4, 3>;
using TetGradf = Dev<float, -1, 4, 3>;
using TriVertsd = Dev<double, -1, 3, 3>;
using TriVerts = Dev<float, -1, 3, 3>;
using Frames = Dev<double, -1, 4, 4>;
// Affines by their rows.
using Affines = Dev<float, -1, 3, 4>;
// Graded field levels, each a FieldLevel packed as int64 words.
using FieldLevels = Dev<int64_t, -1, kFieldLevelWords>;
// An interleaved (n_nodes, k, 3) nodal block.
using Interleaved = Dev<float, -1, -1, 3>;
using HostMatrix = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// The caller's stream, passed from Python as its integer handle.
struct Stream {
    cudaStream_t handle;
    operator cudaStream_t() const { return handle; }
};

namespace nanobind::detail {
template <>
struct type_caster<Stream> {
    NB_TYPE_CASTER(Stream, const_name("int"))

    bool from_python(handle src, uint8_t flags, cleanup_list* cleanup) noexcept {
        make_caster<std::uintptr_t> ptr;
        if (!ptr.from_python(src, flags, cleanup)) return false;
        value.handle = reinterpret_cast<cudaStream_t>(ptr.value);
        return true;
    }
};
}  // namespace nanobind::detail

namespace {

// The message is only built for a check that fails.
template <typename... Parts>
void require(bool ok, const Parts&... what) {
    if (!ok) throw std::invalid_argument((std::string{} + ... + what));
}

// What a launch may put on a grid's second axis, which the device caps.
constexpr std::size_t kMaxGridRows = 65535;

// Every kernel indexes in int, so a count past its range is refused rather than wrapped.
template <std::integral T>
int narrow(T n) {
    require(std::in_range<int>(n), "an array dimension exceeds the int range the kernels index in");
    return static_cast<int>(n);
}

template <typename A>
int extent(const A& a, std::size_t axis = 0) {
    return narrow(a.shape(axis));
}

template <typename T>
auto data_or_null(const std::optional<T>& a) -> decltype(a->data()) {
    return a ? a->data() : nullptr;
}

// A failed launch reports itself only through the thread's last error: no synchronise returns it.
// So a native call reads it on the way out, before the caller can use what the launch was to write.
// It starts cleared, so that an error left by CuPy or the caller, such as a failed allocation, is
// not reported as this call's.
class NativeCall {
public:
    NativeCall() : exceptions_(std::uncaught_exceptions()) { (void)cudaGetLastError(); }
    ~NativeCall() noexcept(false) {
        if (std::uncaught_exceptions() == exceptions_) {
            check_cuda(cudaGetLastError(), "native", "launch");
        }
    }

private:
    nb::gil_scoped_release release_;
    int exceptions_;
};

int block_width(std::size_t k, const char* what) {
    require(k >= 1 && k <= static_cast<std::size_t>(kMaxStageBlock), what);
    return static_cast<int>(k);
}

constexpr nb::call_guard<NativeCall> native_call;

// A device array argument: never converted, since a copy would not be what the kernel writes to.
auto dev(const char* name) { return nb::arg(name).noconvert(); }

// A device array by its rows, each a value of type V: CUDA's vector of as many entries. A pointer a
// kernel loads such a vector through must be aligned to it, which a view into an array may not be.
template <typename V, typename A>
auto* rows(const A& a) {
    require(reinterpret_cast<std::uintptr_t>(a.data()) % alignof(V) == 0,
            "a device array must start aligned to its rows");
    using Row = std::conditional_t<std::is_const_v<typename A::Scalar>, const V, V>;
    return reinterpret_cast<Row*>(a.data());
}

template <typename V, typename A>
auto* rows(const std::optional<A>& a) {
    return a ? rows<V>(*a) : nullptr;
}

// The columns of a stage's block: a list of k arrays, each of n rows.
template <typename V, typename A>
auto pack(const std::vector<A>& arrays, int k, std::size_t n, const char* what) {
    require(arrays.size() == static_cast<std::size_t>(k), what);
    Pack<std::remove_pointer_t<decltype(rows<V>(arrays[0]))>> out;
    for (int c = 0; c < k; ++c) {
        require(arrays[c].shape(0) == n, what);
        out.column[c] = rows<V>(arrays[c]);
    }
    return out;
}

// The per-placement pointers of a list of k arrays, each `rows` long.
template <typename Ptr, typename Array>
std::array<Ptr, kMaxStageBlock> pointers(const std::vector<Array>& arrays, int k,
                                         std::size_t rows, const char* what) {
    require(arrays.size() == static_cast<std::size_t>(k), what);
    std::array<Ptr, kMaxStageBlock> out{};
    for (int c = 0; c < k; ++c) {
        require(arrays[c].shape(0) == rows, what);
        out[c] = arrays[c].data();
    }
    return out;
}

// NaN compares false, so a NaN tolerance would otherwise run every solve to its iteration limit.
void require_tolerance(double tolerance) {
    require(tolerance >= 0.0, "tolerance must be non-negative");
}

// The same for an output a caller may skip: an empty list leaves every pointer null.
template <typename Array>
std::array<float*, kMaxStageBlock> optional_pack(const std::vector<Array>& arrays, int k,
                                                 std::size_t rows, const char* what) {
    if (arrays.empty()) return {};
    return pointers<float*>(arrays, k, rows, what);
}

// cuda.core is imported on the first failure rather than with the extension, since it adds tens of
// milliseconds to the import of a package that only a multi-chunk sweep otherwise needs.
void translate_out_of_memory(const std::exception_ptr& p, void*) {
    try {
        std::rethrow_exception(p);
    } catch (const CudaOutOfMemory& e) {
        const nb::object type = nb::module_::import_("cuda.core").attr("CUDAOutOfMemoryError");
        PyErr_SetString(type.ptr(), e.what());
    }
}

// The matrix whose values are (nnz,), or the parts of one whose are (n_parts, nnz).
template <typename Values>
Csr csr(const In<i32_1d>& row_ptr, const In<i32_1d>& col_idx, const Values& values) {
    const std::size_t last = values.ndim() - 1;
    require(col_idx.shape(0) == values.shape(last), "a CSR must have one column per value");
    return {extent(row_ptr) - 1, extent(col_idx), row_ptr.data(), col_idx.data(), values.data(),
            last == 0 ? 1 : extent(values)};
}

using BlockResult = std::tuple<int, std::vector<double>, std::vector<int>>;

BlockResult as_tuple(PcgResult r) {
    return {r.iterations, std::move(r.relative_residual), std::move(r.column_iterations)};
}

void require_sigma(const AffineTerms* terms, const std::optional<HostMatrix>& sigma,
                   std::size_t k) {
    require(terms == nullptr
                ? !sigma
                : sigma && sigma->shape(0) == k && extent(*sigma, 1) == terms->n_terms(),
            "sigma must be (k, n_terms) and come with terms");
}

SourceTree source_tree(const In<Rows4f>& box, const In<Rows4i>& link,
                       const auto& rec, int n_dir) {
    require(link.shape(0) == box.shape(0), "a source tree needs a link for every box");
    require(extent(rec, 1) == tree_record_floats(n_dir),
            "a source tree's records must be tree_record_floats(n_dir) wide");
    return {rows<float4>(box), rows<int4>(link), rec.data()};
}

}  // namespace

NB_MODULE(_solver_ext, m) {
    nb::register_exception_translator(translate_out_of_memory);
    // Compiled-in limits, exported so the Python layer never restates them.
    m.attr("MAX_STAGE_BLOCK") = kMaxStageBlock;
    m.attr("BLOCK_SIZES") =
        std::apply([](auto... w) { return nb::make_tuple(w...); }, kBlockWidths);

    nb::class_<NativeVCycle>(m, "NativeVCycle")
        .def(nb::init<>(), "An empty hierarchy.")
        .def(
            "add_level",
            [](NativeVCycle& self, const In<i32_1d>& row_ptr, const In<i32_1d>& col_idx,
               const In<f32_1d>& values, const In<f32_1d>& dinv, const In<i32_1d>& p_ptr,
               const In<i32_1d>& p_cols, const In<f16_1d>& p_vals, const In<i32_1d>& r_ptr,
               const In<i32_1d>& r_cols, const In<f16_1d>& r_vals, Stream stream) {
                require(p_cols.shape(0) == p_vals.shape(0) && r_cols.shape(0) == r_vals.shape(0),
                        "each CSR must have one column per value");
                require(dinv.shape(0) + 1 == row_ptr.shape(0), "dinv must have one entry per row");
                require(r_vals.shape(0) == p_vals.shape(0), "R must be the transpose of P");
                require(p_ptr.shape(0) == row_ptr.shape(0), "P must have one row per fine row");
                self.add_level(csr(row_ptr, col_idx, values), extent(r_ptr) - 1, dinv.data(),
                               extent(p_vals), p_ptr.data(), p_cols.data(), p_vals.data(),
                               r_ptr.data(), r_cols.data(), r_vals.data(), stream);
            },
            native_call, dev("row_ptr"), dev("col_idx"), dev("values"), dev("dinv"), dev("p_ptr"),
            dev("p_cols"), dev("p_vals"), dev("r_ptr"), dev("r_cols"), dev("r_vals"),
            nb::arg("stream"),
            "Append a level, finest first: its matrix as an fp32 CSR whose rows sum to zero, the "
            "l1-Jacobi scaling, and the prolongator and its transpose as fp16 CSRs with sorted "
            "columns. The arrays are copied.")
        .def(
            "set_coarse",
            [](NativeVCycle& self, const In<f16_2d>& ainv, const In<f32_1d>& scale, Stream stream) {
                require(ainv.shape(0) == ainv.shape(1), "coarse inverse must be square");
                require(scale.shape(0) == ainv.shape(0), "scale must have one entry per row");
                self.set_coarse(extent(ainv), ainv.data(), scale.data(), stream);
            },
            native_call, dev("ainv"), dev("scale"), nb::arg("stream"),
            "Set the coarsest level's inverse, whose row i is scale[i] * ainv[i], which completes "
            "the hierarchy.")
        .def_prop_ro("n_levels", &NativeVCycle::n_levels, "Sparse levels above the coarsest.");

    m.def(
        "aggregate_rows",
        [](const In<i32_1d>& row_ptr, const In<i32_1d>& col_idx, const In<f32_1d>& values,
           const f32_1d& dinv, const i32_1d& aggregates, Stream stream) {
            const Csr a = csr(row_ptr, col_idx, values);
            require(extent(dinv) == a.n && extent(aggregates) == a.n,
                    "dinv and aggregates must have one entry per row");
            return aggregate_rows(a, dinv.data(), aggregates.data(), stream);
        },
        native_call, dev("row_ptr"), dev("col_idx"), dev("values"), dev("dinv"), dev("aggregates"),
        nb::arg("stream"),
        "Fills dinv with a CSR matrix's l1-Jacobi scaling 1 / (sign(a_ii) sum_j |a_ij|) and "
        "aggregates with the coarse row each row joins, by strength of coupling relative to those "
        "sums. Returns the number of coarse rows.");

    nb::class_<AffineTerms>(m, "AffineTerms")
        .def(
            "__init__",
            [](AffineTerms* self, const In<i32_1d>& row_ptr, const In<i32_1d>& col_idx,
               const In<f32_2d>& values, Stream stream) {
                const Csr parts = csr(row_ptr, col_idx, values);
                require(parts.n_parts >= 1 && parts.n_parts <= AffineTerms::kMaxTerms,
                        "AffineTerms: between 1 and 256 parts");
                new (self) AffineTerms(parts, stream);
            },
            native_call, dev("row_ptr"), dev("col_idx"), dev("values"), nb::arg("stream"),
            "The operator A(sigma) = sum_t sigma_t A_t from its parts' values (n_terms, nnz) on "
            "one CSR pattern. Every part's rows must sum to zero.")
        .def_prop_ro("n_terms", &AffineTerms::n_terms, "Parts of the operator.");

    nb::class_<PcgAmgSolver>(m, "PcgAmgSolver")
        .def(
            "__init__",
            [](PcgAmgSolver* self, const In<i32_1d>& row_ptr, const In<i32_1d>& col_idx,
               const In<f32_1d>& values, Stream stream) {
                new (self) PcgAmgSolver(csr(row_ptr, col_idx, values), stream);
            },
            native_call, dev("row_ptr"), dev("col_idx"), dev("values"), nb::arg("stream"),
            "A symmetric matrix whose rows sum to zero. Its diagonal is implied and not read.")
        .def_prop_ro("n", &PcgAmgSolver::n, "Rows of the matrix.")
        .def(
            "apply",
            [](PcgAmgSolver& self, const In<f32_2d>& X, const f32_2d& Y, Stream stream,
               AffineTerms* terms, const std::optional<HostMatrix>& sigma) {
                const std::size_t k = X.shape(1);
                require(extent(X) == self.n() && Y.shape(0) == X.shape(0) && Y.shape(1) == k,
                        "X and Y must both be (n, k)");
                require_sigma(terms, sigma, k);
                self.apply(X.data(), Y.data(), narrow(k), stream, terms, data_or_null(sigma));
            },
            native_call, dev("X"), dev("Y"), nb::arg("stream"), nb::arg("terms") = nb::none(),
            dev("sigma") = nb::none(),
            "Y = A X for fp32 (n, k) operands, k in BLOCK_SIZES, in the arithmetic a solve applies "
            "A in. terms and sigma replace the matrix as in solve. A column's product does not "
            "depend on the block's others.")
        .def(
            "solve",
            [](PcgAmgSolver& self, NativeVCycle& preconditioner, const In<f32_2d>& B,
               const f64_2d& X, double tolerance, int max_iters, Stream stream,
               const std::optional<In<f32_2d>>& X0, AffineTerms* terms,
               const std::optional<HostMatrix>& sigma) {
                require_tolerance(tolerance);
                const std::size_t n = self.n();
                const std::size_t k = B.shape(1);
                require(B.shape(0) == n && X.shape(0) == n && X.shape(1) == k &&
                            (!X0 || (X0->shape(0) == n && X0->shape(1) == k)),
                        "B, X and X0 must all be (n, k)");
                require_sigma(terms, sigma, k);
                return as_tuple(self.solve(preconditioner, B.data(), X.data(), narrow(k),
                                           tolerance, max_iters, stream, data_or_null(X0), terms,
                                           data_or_null(sigma)));
            },
            native_call, nb::arg("preconditioner"), dev("B"), dev("X"), nb::arg("tolerance"),
            nb::arg("max_iters"), nb::arg("stream"), dev("X0") = nb::none(),
            nb::arg("terms") = nb::none(), dev("sigma") = nb::none(),
            "Solve A X = B for the k columns of (n, k) operands, k in BLOCK_SIZES, from X0 or "
            "zero. B and X0 are fp32 and X fp64. Given terms and a host sigma (k, n_terms), column "
            "c's matrix is terms' A(sigma[c]) instead. Returns the block's iterations and each "
            "column's relative residual and iterations. A column's result does not depend on the "
            "block's others.");

    m.def(
        "p1_gradients",
        [](const In<Rows3d>& nodes_mm, const In<Tets>& tet_nodes, const TetGradd& g,
           const f64_1d& vols, Stream stream) {
            const std::size_t n_tet = tet_nodes.shape(0);
            require(g.shape(0) == n_tet && vols.shape(0) == n_tet,
                    "p1_gradients: g and vols must have one entry per tet");
            launch_p1_gradients(nodes_mm.data(), tet_nodes.data(), g.data(), vols.data(),
                                narrow(n_tet), stream);
        },
        native_call, dev("nodes_mm"), dev("tet_nodes"), dev("g"), dev("vols"), nb::arg("stream"),
        "P1 basis-function gradients (n_tet, 4, 3) in 1/m and element volumes in m^3, from node "
        "coordinates in millimetres; writes into caller-allocated g/vols.");

    m.def(
        "dadt_block",
        [](const In<Rows3d>& pos_m, const In<Rows3d>& mom, const In<Frames>& transforms,
           const In<Rows3d>& nodes_mm, const Interleaved& out, float didt, Stream stream) {
            require(mom.shape(0) == pos_m.shape(0),
                    "dadt_block: pos_m and mom must have one row per dipole");
            require(out.shape(0) == nodes_mm.shape(0) && out.shape(1) == transforms.shape(0),
                    "dadt_block: out must be (n_nodes, k, 3)");
            require(transforms.shape(0) <= kMaxGridRows,
                    "dadt_block: at most 65535 transforms a call");
            launch_dadt_block(rows<double3>(pos_m), rows<double3>(mom), transforms.data(),
                              extent(pos_m), extent(transforms), rows<double3>(nodes_mm),
                              extent(nodes_mm), rows<float3>(out), didt, stream);
        },
        native_call, dev("pos_m"), dev("mom"), dev("transforms"), dev("nodes_mm"), dev("out"),
        nb::arg("didt"), nb::arg("stream"),
        "dA/dt at nodes (mm) for k placements of one coil, out (n_nodes, k, 3): coil-frame dipoles "
        "(m) and moments, and (k, 4, 4) coil-to-head affines in mm.");

    m.def(
        "rhs_operator_fill",
        [](const In<TetGradd>& g, const In<f64_1d>& scale, const In<Tets>& tet_nodes,
           const In<i32_1d>& ptr, const In<i32_1d>& idx, const In<i32_1d>& indptr,
           const In<i32_1d>& indices, const Rows4f& op, Stream stream) {
            require(op.shape(0) == indices.shape(0) && ptr.shape(0) == indptr.shape(0) &&
                        scale.shape(0) == g.shape(0) && tet_nodes.shape(0) == g.shape(0),
                    "rhs_operator_fill: shape mismatch");
            launch_rhs_operator_fill(g.data(), scale.data(), tet_nodes.data(), ptr.data(),
                                     idx.data(), indptr.data(), indices.data(), op.data(),
                                     extent(indptr) - 1, stream);
        },
        native_call, dev("g"), dev("scale"), dev("tet_nodes"), dev("ptr"), dev("idx"),
        dev("indptr"), dev("indices"), dev("op"), nb::arg("stream"),
        "Build the forward RHS operator over the stiffness pattern: op is (nnz, 4), each row a "
        "packed (Bx, By, Bz, column); scale is neg_vc / 4 in float64.");

    m.def(
        "rhs_operator_apply",
        [](const In<i32_1d>& indptr, const In<Rows4f>& op, const In<Interleaved>& a,
           const f32_2d& b, Stream stream) {
            const std::size_t n_nodes = indptr.shape(0) - 1;
            const int k = block_width(a.shape(1), "rhs_operator_apply: bad block size");
            require(a.shape(0) == n_nodes && b.shape(0) == n_nodes && extent(b, 1) == k,
                    "rhs_operator_apply: shape mismatch");
            launch_rhs_operator(indptr.data(), op.data(), a.data(), b.data(), narrow(n_nodes), k,
                                stream);
        },
        native_call, dev("indptr"), dev("op"), dev("a"), dev("b"), nb::arg("stream"),
        "b = B a for an interleaved (n_nodes, k, 3) nodal dA/dt; writes row-major (n_nodes, k) "
        "float32. Each column's sum order is independent of k.");

    m.def(
        "dadt_node_to_element",
        [](const In<Rows3f>& dadt_nodes, const In<Tets>& tet_nodes, const Rows3f& out,
           Stream stream) {
            require(out.shape(0) == tet_nodes.shape(0),
                    "dadt_node_to_element: out must have one row per tet");
            launch_dadt_element_average(dadt_nodes.data(), tet_nodes.data(), out.data(),
                                        extent(tet_nodes), stream);
        },
        native_call, dev("dadt_nodes"), dev("tet_nodes"), dev("out"), nb::arg("stream"),
        "Average nodal dA/dt onto tetrahedra; writes into caller-allocated out.");

    m.def(
        "rhs_assemble_parts",
        [](const In<Rows3f>& dadt_elm, const In<TetGradf>& g, const In<f32_1d>& neg_vc,
           const In<i8_1d>& part, const In<i32_1d>& ptr, const In<i32_1d>& idx, const f32_2d& b,
           Stream stream) {
            require(ptr.shape(0) == b.shape(1) + 1, "rhs_assemble_parts: ptr must be n_nodes + 1");
            require(dadt_elm.shape(0) == g.shape(0) && neg_vc.shape(0) == g.shape(0) &&
                        part.shape(0) == g.shape(0),
                    "rhs_assemble_parts: dadt_elm, g, neg_vc and part must be per tetrahedron");
            launch_rhs_parts(dadt_elm.data(), g.data(), neg_vc.data(), part.data(), ptr.data(),
                             idx.data(), b.data(), extent(b), extent(b, 1), stream);
        },
        native_call, dev("dadt_elm"), dev("g"), dev("neg_vc"), dev("part"), dev("ptr"), dev("idx"),
        dev("b"), nb::arg("stream"),
        "Every part's RHS in one pass: b[q] sums, corner by corner in each node's CSR order, the "
        "contributions of the elements with part[e] == q.");

    m.def(
        "tet_lowest_node",
        [](const In<i32_1d>& inverse, const In<Tets>& tet_nodes, const i32_1d& lowest,
           Stream stream) {
            require(lowest.shape(0) == tet_nodes.shape(0),
                    "tet_lowest_node: lowest must have one entry per tet");
            launch_tet_lowest_node(inverse.data(), tet_nodes.data(), lowest.data(),
                                   extent(tet_nodes), stream);
        },
        native_call, dev("inverse"), dev("tet_nodes"), dev("lowest"), nb::arg("stream"),
        "Smallest permuted node index of each tetrahedron, the sort key of the Morton layout.");

    m.def(
        "count_incident_node_csr",
        [](const In<Tets>& tet_nodes, const In<i32_1d>& ptr, const In<i32_1d>& idx,
           const i32_1d& out_ptr, Stream stream) {
            require(ptr.shape(0) == out_ptr.shape(0),
                    "count_incident_node_csr: ptr and out_ptr must both be n_seg + 1");
            return count_incident_node_csr(tet_nodes.data(), ptr.data(), idx.data(), out_ptr.data(),
                                           extent(out_ptr) - 1, stream);
        },
        native_call, dev("tet_nodes"), dev("ptr"), dev("idx"), dev("out_ptr"), nb::arg("stream"),
        "Row offsets of the distinct nodes of the tetrahedra in each segment of a corner CSR. "
        "Fills out_ptr and returns nnz, the length to allocate the column index at. "
        "Synchronises the stream.");

    m.def(
        "fill_incident_node_csr",
        [](const In<Tets>& tet_nodes, const In<i32_1d>& ptr, const In<i32_1d>& idx,
           const In<i32_1d>& out_ptr, const i32_1d& out_idx, Stream stream) {
            require(ptr.shape(0) == out_ptr.shape(0),
                    "fill_incident_node_csr: ptr and out_ptr must both be n_seg + 1");
            fill_incident_node_csr(tet_nodes.data(), ptr.data(), idx.data(), out_ptr.data(),
                                   out_idx.data(), extent(out_ptr) - 1, stream);
        },
        native_call, dev("tet_nodes"), dev("ptr"), dev("idx"), dev("out_ptr"), dev("out_idx"),
        nb::arg("stream"), "Fill the column index for the rows count_incident_node_csr sized.");

    m.def(
        "count_patch_csr",
        [](const In<i32_1d>& r1_ptr, const In<i32_1d>& r1_idx, const In<i32_1d>& neighbour,
           int min_nodes, const i32_1d& out_ptr, Stream stream) {
            require(neighbour.shape(0) == r1_idx.shape(0),
                    "count_patch_csr: neighbour must have one entry per first-ring node");
            require(out_ptr.shape(0) == r1_ptr.shape(0),
                    "count_patch_csr: r1_ptr and out_ptr must both be n_slots + 1");
            return count_patch_csr(r1_ptr.data(), r1_idx.data(), neighbour.data(), min_nodes,
                                   out_ptr.data(), extent(r1_ptr) - 1, stream);
        },
        native_call, dev("r1_ptr"), dev("r1_idx"), dev("neighbour"), nb::arg("min_nodes"),
        dev("out_ptr"), nb::arg("stream"),
        "Row offsets of the recovery patches: a slot reaching fewer than min_nodes grows to the "
        "union of its neighbours' rings. Same convention as count_incident_node_csr.");

    m.def(
        "fill_patch_csr",
        [](const In<i32_1d>& r1_ptr, const In<i32_1d>& r1_idx, const In<i32_1d>& neighbour,
           int min_nodes, const In<i32_1d>& out_ptr, const i32_1d& out_idx, Stream stream) {
            require(neighbour.shape(0) == r1_idx.shape(0),
                    "fill_patch_csr: neighbour must have one entry per first-ring node");
            require(out_ptr.shape(0) == r1_ptr.shape(0),
                    "fill_patch_csr: r1_ptr and out_ptr must both be n_slots + 1");
            fill_patch_csr(r1_ptr.data(), r1_idx.data(), neighbour.data(), min_nodes,
                           out_ptr.data(), out_idx.data(), extent(r1_ptr) - 1, stream);
        },
        native_call, dev("r1_ptr"), dev("r1_idx"), dev("neighbour"), nb::arg("min_nodes"),
        dev("out_ptr"), dev("out_idx"), nb::arg("stream"),
        "Fill the column index for the rows count_patch_csr sized.");

    m.def(
        "assemble_stiffness_values",
        [](const In<TetGradd>& g, const In<f64_1d>& scale, const In<Tets>& tet_nodes,
           const In<i32_1d>& ptr, const In<i32_1d>& idx, const In<i32_1d>& indptr,
           const In<i32_1d>& indices, const f64_1d& data, Stream stream) {
            require(data.shape(0) == indices.shape(0) && ptr.shape(0) == indptr.shape(0) &&
                        scale.shape(0) == g.shape(0) && tet_nodes.shape(0) == g.shape(0),
                    "assemble_stiffness_values: shape mismatch");
            launch_stiffness_rows(g.data(), scale.data(), tet_nodes.data(), ptr.data(), idx.data(),
                                  indptr.data(), indices.data(), data.data(), extent(indptr) - 1,
                                  stream);
        },
        native_call, dev("g"), dev("scale"), dev("tet_nodes"), dev("ptr"), dev("idx"),
        dev("indptr"), dev("indices"), dev("data"), nb::arg("stream"),
        "Fill a CSR pattern's values with the stiffness matrix, one thread per row.");

    m.def(
        "reconstruct_e_nodal_block",
        [](const In<f64_2d>& v_block, const In<Tets>& tet_nodes, const In<TetGradf>& g,
           const In<Interleaved>& dadt_nodes, const std::vector<Rows3f>& e_out,
           const std::vector<f32_1d>& magn_out, Stream stream) {
            const int k = block_width(v_block.shape(1), "reconstruct_e_nodal_block: bad width");
            const std::size_t kd = dadt_nodes.shape(1);
            require(dadt_nodes.shape(0) == v_block.shape(0) &&
                        (kd == static_cast<std::size_t>(k) || kd == 1),
                    "reconstruct_e_nodal_block: dadt_nodes must be (n_nodes, k or 1, 3)");
            const std::size_t n_tet = tet_nodes.shape(0);
            require(g.shape(0) == n_tet, "reconstruct_e_nodal_block: g must have one row per tet");
            const char* bad = "reconstruct_e_nodal_block: e_out and magn_out must be k arrays";
            const auto eo = optional_pack(e_out, k, n_tet, bad);
            const auto mo = optional_pack(magn_out, k, n_tet, bad);
            launch_reconstruct_nodal_block(v_block.data(), tet_nodes.data(), g.data(),
                                           dadt_nodes.data(), kd == 1, eo.data(), mo.data(),
                                           narrow(n_tet), k, stream);
        },
        native_call, dev("v_block"), dev("tet_nodes"), dev("g"), dev("dadt_nodes"), dev("e_out"),
        dev("magn_out"), nb::arg("stream"),
        "E and its magnitude per tetrahedron from k potentials and nodal dA/dt, averaged onto each "
        "element in the kernel. An empty e_out or magn_out is not written. dadt_nodes is "
        "interleaved (n_nodes, k, 3), or (n_nodes, 1, 3) for one field every placement shares.");

    m.def(
        "mark_outer_boundary",
        [](const In<Tets>& tet_nodes, const In<i32_1d>& ptr, const In<i32_1d>& idx,
           const i32_1d& is_boundary, Stream stream) {
            const std::size_t n_tet = tet_nodes.shape(0);
            require(idx.shape(0) == n_tet * 4,
                    "mark_outer_boundary: idx must hold one entry per tet corner");
            require(ptr.shape(0) == is_boundary.shape(0) + 1,
                    "mark_outer_boundary: ptr must hold n_nodes + 1 entries");
            launch_mark_outer_boundary(tet_nodes.data(), ptr.data(), idx.data(), is_boundary.data(),
                                       narrow(n_tet), stream);
        },
        native_call, dev("tet_nodes"), dev("ptr"), dev("idx"), dev("is_boundary"),
        nb::arg("stream"),
        "Mark the nodes of every face owned by exactly one tet, counted over the node2corner "
        "incidence CSR. is_boundary is only ever set, so it arrives zeroed.");

    m.def(
        "spr_weights",
        [](const In<Rows3d>& nodes_mm, const In<Tets>& tet_nodes, const In<f32_1d>& vols,
           const In<i32_1d>& ptr, const In<i32_1d>& idx, const std::optional<In<i32_1d>>& slot_node,
           const In<i32_1d>& is_boundary, const f32_1d& w, const i32_1d& n_fallback,
           Stream stream) {
            const std::size_t n_slots = ptr.shape(0) - 1;
            require(w.shape(0) == idx.shape(0), "spr_weights: w must have one entry per corner");
            require(vols.shape(0) == tet_nodes.shape(0),
                    "spr_weights: vols must have one entry per tet");
            require(!slot_node || slot_node->shape(0) == n_slots,
                    "spr_weights: slot_node must have one entry per slot");
            require(is_boundary.shape(0) == nodes_mm.shape(0),
                    "spr_weights: is_boundary must have one entry per node");
            require(n_fallback.shape(0) == 1, "spr_weights: n_fallback must hold one counter");
            launch_spr_weights(nodes_mm.data(), tet_nodes.data(), vols.data(), ptr.data(),
                               idx.data(), data_or_null(slot_node), is_boundary.data(), w.data(),
                               n_fallback.data(), narrow(n_slots), stream);
        },
        native_call, dev("nodes_mm"), dev("tet_nodes"), dev("vols"), dev("ptr"), dev("idx"),
        dev("slot_node"), dev("is_boundary"), dev("w"), dev("n_fallback"), nb::arg("stream"),
        "One scalar patch weight per corner. Pass slot_node=None when a slot is a node. "
        "is_boundary is one int per node, zero to fit it; n_fallback is one counter the kernel "
        "adds to.");

    m.def(
        "skin_normals",
        [](const In<Rows3d>& nodes_mm, const In<Tris>& tris, const In<i32_1d>& node_ptr,
           const In<i32_1d>& node_idx, const Rows3d& out, Stream stream) {
            const std::size_t n_tri = tris.shape(0);
            require(out.shape(0) == n_tri, "skin_normals: tris and out must be (n_tri, 3)");
            require(node_idx.shape(0) == 3 * n_tri,
                    "skin_normals: node_idx must hold every corner");
            require(node_ptr.shape(0) == nodes_mm.shape(0) + 1,
                    "skin_normals: node_ptr must have one entry per node and one more");
            launch_skin_normals(nodes_mm.data(), tris.data(), node_ptr.data(), node_idx.data(),
                                out.data(), narrow(n_tri), extent(node_ptr) - 1, stream);
        },
        native_call, dev("nodes_mm"), dev("tris"), dev("node_ptr"), dev("node_idx"), dev("out"),
        nb::arg("stream"),
        "Smoothed outward skin-triangle normals. node_ptr/node_idx is a node-to-corner CSR over "
        "the triangles, and its order is the order every node's smoothing sums in.");

    m.def(
        "ray_first_hit",
        [](const In<Rows3d>& origins, const In<Rows3d>& directions, const In<TriVertsd>& verts,
           const f64_1d& out_t, double min_t, Stream stream) {
            const std::size_t n_rays = origins.shape(0);
            require(directions.shape(0) == n_rays,
                    "ray_first_hit: origins and directions must both be (n_rays, 3)");
            require(out_t.shape(0) == n_rays, "ray_first_hit: out_t must have one entry per ray");
            launch_ray_first_hit(origins.data(), directions.data(), verts.data(), out_t.data(),
                                 narrow(n_rays), extent(verts), min_t, stream);
        },
        native_call, dev("origins"), dev("directions"), dev("verts"), dev("out_t"),
        nb::arg("min_t"), nb::arg("stream"),
        "Moller-Trumbore first-hit distance per ray against a triangle surface; +inf where the "
        "ray misses. Hits nearer than min_t are skipped, so a ray leaving one surface does not "
        "hit the one it started on.");

    m.def(
        "hpr_weights",
        [](const In<Rows3d>& nodes_m, const In<i32_1d>& pptr, const In<i32_1d>& pidx,
           const In<i32_1d>& slot_node, const Rows3f& w, const i32_1d& status, Stream stream,
           const std::optional<In<i32_1d>>& active) {
            const std::size_t n_slots = pptr.shape(0) - 1;
            require(w.shape(0) == pidx.shape(0), "hpr_weights: w must be (nnz, 3)");
            require(slot_node.shape(0) == n_slots && status.shape(0) == n_slots,
                    "hpr_weights: slot_node/status must be per slot");
            launch_hpr_weights(nodes_m.data(), pptr.data(), pidx.data(), slot_node.data(), w.data(),
                               status.data(), data_or_null(active),
                               active ? extent(*active) : narrow(n_slots), stream);
        },
        native_call, dev("nodes_m"), dev("pptr"), dev("pidx"), dev("slot_node"), dev("w"),
        dev("status"), nb::arg("stream"), dev("active") = nb::none(),
        "Harmonic-constrained potential-recovery weights: grad_v[s] = sum_m w[s,m] v[m], with "
        "nodes_m in metres so that the weights carry 1/m. "
        "status is the rung the fit took, counted down from the widest basis: 0 harmonic cubic, "
        "1 harmonic quadratic, 2 linear, 3 no gradient determined.");

    m.def(
        "hpr_grad",
        [](const In<f64_2d>& v_block, const In<Rows3f>& w, const In<i32_1d>& pptr,
           const In<i32_1d>& pidx, const In<i32_1d>& slot_node, const In<Interleaved>& dadt_nodes,
           const std::vector<Rows3f>& e_slots, const f32_1d& work, Stream stream,
           const std::optional<In<i32_1d>>& active) {
            const int k = block_width(e_slots.size(), "hpr_grad: bad list sizes");
            const int stride = extent(v_block, 1);
            require(stride >= k, "hpr_grad: v_block has fewer columns than placements");
            const std::size_t n_nodes = v_block.shape(0);
            const std::size_t n_slots = pptr.shape(0) - 1;
            const std::size_t kd = dadt_nodes.shape(1);
            require(w.shape(0) == pidx.shape(0), "hpr_grad: w must be (nnz, 3)");
            require(slot_node.shape(0) == n_slots, "hpr_grad: slot_node must be per slot");
            require(dadt_nodes.shape(0) == n_nodes &&
                        (kd == static_cast<std::size_t>(k) || kd == 1),
                    "hpr_grad: dadt_nodes must be (n_nodes, k or 1, 3)");
            require(work.shape(0) >= hpr_grad_work_size(narrow(n_nodes), k),
                    "hpr_grad: work is smaller than hpr_grad_work_size");
            const auto out = pointers<float*>(e_slots, k, n_slots,
                                          "hpr_grad: e_slots must be k (n_slots, 3)");
            launch_hpr_grad(v_block.data(), w.data(), pptr.data(), pidx.data(), slot_node.data(),
                            dadt_nodes.data(), static_cast<std::int64_t>(3 * kd), kd == 1 ? 0 : 3,
                            out.data(), narrow(n_slots), data_or_null(active),
                            active ? extent(*active) : narrow(n_slots), k, stride, narrow(n_nodes),
                            work.data(), stream);
        },
        native_call, dev("v_block"), dev("w"), dev("pptr"), dev("pidx"), dev("slot_node"),
        dev("dadt_nodes"), dev("e_slots"), dev("work"), nb::arg("stream"),
        dev("active") = nb::none(),
        "Recovered E on slots from the nodal potential: E = -grad_v - dA/dt, with dA/dt taken "
        "exactly at the node. dadt_nodes is interleaved "
        "(n_nodes, k, 3), or (n_nodes, 1, 3) for one field every placement shares; work holds "
        "hpr_grad_work_size float32s.");

    m.def("hpr_grad_work_size", &hpr_grad_work_size, nb::arg("n_nodes"), nb::arg("k"),
          "float32s of work hpr_grad needs.");

    m.def(
        "recover_nodes",
        [](const std::vector<In<Rows3f>>& e_in, const In<f32_1d>& w, const In<i32_1d>& ptr,
           const In<i32_1d>& idx, const std::vector<Rows3f>& e_slots, Stream stream) {
            const int k = block_width(e_in.size(), "recover_nodes: bad list sizes");
            const std::size_t n_slots = ptr.shape(0) - 1;
            require(w.shape(0) == idx.shape(0), "recover_nodes: w must match idx");
            const auto in = pointers<const float*>(e_in, k, e_in[0].shape(0),
                                               "recover_nodes: e_in must be k (n_tet, 3)");
            const auto out = pointers<float*>(e_slots, k, n_slots,
                                          "recover_nodes: e_slots must be k (n_slots, 3)");
            launch_recover_nodes(in.data(), w.data(), ptr.data(), idx.data(), out.data(),
                                 narrow(n_slots), k, stream);
        },
        native_call, dev("e_in"), dev("w"), dev("ptr"), dev("idx"), dev("e_slots"),
        nb::arg("stream"),
        "Patch gather E*[s] = sum_c w[c] E[c>>2] for <=8 placements; the operator is read once "
        "for the whole block and a column's result does not depend on k.");

    m.def(
        "recover_elements",
        [](const std::vector<In<Rows3f>>& e_slots, const In<i32_1d>& slot_of_corner,
           const std::vector<Rows3f>& e_out, const std::vector<f32_1d>& magn_out, Stream stream,
           const std::optional<In<i32_1d>>& active) {
            const int k = block_width(e_slots.size(), "recover_elements: bad list sizes");
            const std::size_t n_tet = slot_of_corner.shape(0) / 4;
            require(slot_of_corner.shape(0) % 4 == 0,
                    "recover_elements: slot_of_corner must be (4 * n_tet,)");
            require(reinterpret_cast<std::uintptr_t>(slot_of_corner.data()) % 16 == 0,
                    "recover_elements: slot_of_corner must start 16-byte aligned");
            const char* bad = "recover_elements: e_out and magn_out must be k arrays of n_tet";
            const auto in = pointers<const float*>(e_slots, k, e_slots[0].shape(0),
                                               "recover_elements: e_slots must be k (n_slots, 3)");
            const auto eo = optional_pack(e_out, k, n_tet, bad);
            const auto mo = optional_pack(magn_out, k, n_tet, bad);
            launch_recover_elements(in.data(), slot_of_corner.data(), eo.data(), mo.data(),
                                    narrow(n_tet), data_or_null(active),
                                    active ? extent(*active) : narrow(n_tet), k, stream);
        },
        native_call, dev("e_slots"), dev("slot_of_corner"), dev("e_out"), dev("magn_out"),
        nb::arg("stream"), dev("active") = nb::none(),
        "Sample the recovered field back at the barycentres and take its magnitude. An empty "
        "e_out or magn_out is not written.");

    m.attr("SUMMARY_LAYOUT") = nb::make_tuple(kSummaryPeak, kSummaryPeakLocation,
                                              kSummaryCenterOfGravity, kSummaryMean, kSummaryStd,
                                              kSummaryQuantiles);
    m.def("region_stats_work_size", &region_stats_work_size, nb::arg("k"),
          "Bytes of workspace region_stats needs for k fields.");
    m.def(
        "region_stats",
        [](const std::vector<In<f32_1d>>& fields, const In<i32_1d>& index, const In<u32_1d>& w,
           const In<Rows3f>& bary, std::uint64_t total, double scale,
           const std::vector<double>& qs, int anchor, const std::vector<double>& fracs,
           double cog_frac, const u8_1d& work, const f64_2d& out, Stream stream) {
            const int k = block_width(fields.size(), "region_stats: between 1 and 8 fields");
            const auto columns =
                pack<float>(fields, k, fields[0].shape(0), "region_stats: bad field sizes");
            const std::size_t n = index.shape(0);
            const int n_q = narrow(qs.size());
            const int n_f = narrow(fracs.size());
            require(w.shape(0) == n && bary.shape(0) == n && extent(out) == k &&
                        extent(out, 1) == kSummaryQuantiles + n_q + n_f &&
                        work.shape(0) == region_stats_work_size(k),
                    "region_stats: shape mismatch");
            launch_region_stats(columns, k, narrow(n), index.data(), w.data(), rows<float3>(bary),
                                total, scale, qs.data(), n_q, anchor, fracs.data(), n_f, cog_frac,
                                work.data(), out.data(), stream);
        },
        native_call, dev("fields"), dev("index"), dev("w"), dev("bary"), nb::arg("total"),
        nb::arg("scale"), nb::arg("qs"), nb::arg("anchor"), nb::arg("fracs"), nb::arg("cog_frac"),
        dev("work"), dev("out"), nb::arg("stream"),
        "Volume-weighted statistics of up to 8 float32 fields over one region. w are the region's "
        "volumes in fixed point, scale units per m^3, summing to total. out is (k, "
        "SUMMARY_LAYOUT[-1] + len(qs) + len(fracs)): the entries SUMMARY_LAYOUT gives offsets for, "
        "then the quantiles qs, then the volume at or above fracs[f] times quantile qs[anchor]. "
        "The centre of gravity is taken over the elements at or above cog_frac times that "
        "quantile.");
    m.def(
        "accumulate_moments",
        [](const std::vector<In<f32_1d>>& fields, const std::optional<In<i32_1d>>& index, int count,
           const f32_1d& mean, const f32_1d& squares, Stream stream) {
            const int k = block_width(fields.size(), "accumulate_moments: between 1 and 8 fields");
            const auto columns =
                pack<float>(fields, k, fields[0].shape(0), "accumulate_moments: bad field sizes");
            const std::size_t n = mean.shape(0);
            require(squares.shape(0) == n && n == (index ? index->shape(0) : fields[0].shape(0)),
                    "accumulate_moments: mean, squares and index must share a length");
            launch_accumulate_moments(columns, k, data_or_null(index), count, mean.data(),
                                      squares.data(), narrow(n), stream);
        },
        native_call, dev("fields"), dev("index").none(), nb::arg("count"), dev("mean"),
        dev("squares"), nb::arg("stream"),
        "Takes the fields, in order, into the running mean and sum of squared deviations of the "
        "count before them, at the elements index (every element when None).");
    m.def(
        "roi_means",
        [](const std::vector<In<f32_1d>>& fields, const In<i32_1d>& roi_ptr,
           const In<i32_1d>& elem, const In<f32_1d>& weight, const f32_2d& out, Stream stream) {
            const int k = block_width(fields.size(), "roi_means: between 1 and 8 fields");
            const auto columns =
                pack<float>(fields, k, fields[0].shape(0), "roi_means: bad field sizes");
            const int n_roi = narrow(roi_ptr.shape(0)) - 1;
            require(elem.shape(0) == weight.shape(0) && extent(out) == k &&
                        extent(out, 1) == n_roi,
                    "roi_means: out must be (k, n_roi) and elem and weight one length");
            launch_roi_means(columns, k, roi_ptr.data(), elem.data(), weight.data(), n_roi,
                             out.data(), stream);
        },
        native_call, dev("fields"), dev("roi_ptr"), dev("elem"), dev("weight"), dev("out"),
        nb::arg("stream"),
        "out (k, n_roi): each field's weighted mean over each ROI, summed in a fixed order.");

    m.def(
        "basis_project",
        [](const In<f32_2d>& q, const In<f32_2d>& b, const f32_3d& partials, const f32_2d& y,
           Stream stream) {
            const std::size_t mq = q.shape(1);
            const std::size_t k = b.shape(1);
            require(b.shape(0) == q.shape(0) && y.shape(0) == mq && y.shape(1) == k &&
                        partials.shape(0) > 0 && partials.shape(1) == mq && partials.shape(2) == k,
                    "basis_project: q (n, m), b (n, k), partials (tiles, m, k), y (m, k)");
            launch_basis_project(q.data(), b.data(), extent(q), narrow(mq), narrow(k),
                                 extent(partials), partials.data(), y.data(), stream);
        },
        native_call, dev("q"), dev("b"), dev("partials"), dev("y"), nb::arg("stream"),
        "y = q^T b in fp32 for up to 8 columns, summed over the rows in partials.shape[0] runs; a "
        "column's result does not depend on k.");

    m.def(
        "basis_expand",
        [](const In<f32_2d>& q, const In<f32_2d>& y, const f32_2d& out, Stream stream) {
            require(y.shape(0) == q.shape(1) && out.shape(0) == q.shape(0) &&
                        out.shape(1) == y.shape(1),
                    "basis_expand: q (n, m), y (m, k), out (n, k)");
            launch_basis_expand(q.data(), y.data(), extent(q), extent(q, 1), extent(y, 1),
                                out.data(), stream);
        },
        native_call, dev("q"), dev("y"), dev("out"), nb::arg("stream"),
        "out = q y in fp32 for up to 8 columns; a column's result does not depend on k.");

    m.def(
        "place_transforms",
        [](const In<Rows3d>& centers, const std::optional<In<Rows3d>>& handles,
           const In<f64_1d>& dists, const In<TriVertsd>& verts, const In<Rows3d>& tnorm,
           const Frames& out, const std::optional<i32_1d>& degenerate, Stream stream) {
            const std::size_t n_pl = centers.shape(0);
            const std::size_t n_tri = verts.shape(0);
            require((!handles || handles->shape(0) == n_pl) && dists.shape(0) == n_pl &&
                        out.shape(0) == n_pl && (!degenerate || degenerate->shape(0) == n_pl),
                    "place_transforms: handles, dists, out and degenerate must be per placement");
            require(tnorm.shape(0) == n_tri,
                    "place_transforms: verts and tnorm must be per triangle");
            launch_place(centers.data(), data_or_null(handles), dists.data(), verts.data(),
                         tnorm.data(), out.data(), data_or_null(degenerate), narrow(n_pl),
                         narrow(n_tri), stream);
        },
        native_call, dev("centers"), dev("handles"), dev("dists"), dev("verts"), dev("tnorm"),
        dev("out"), dev("degenerate"), nb::arg("stream"),
        "Batched closest-point scalp projection + coil frame; writes (P, 4, 4) row-major out "
        "and a (P,) flag marking placements whose handle left the in-plane axis undefined, or "
        "whose centre was not finite. Pass handles=None for the projection and normal alone, "
        "with degenerate=None.");

    m.def(
        "disc_normals",
        [](const In<Rows3d>& points, const In<Rows3d>& facing, const In<TriVertsd>& verts,
           const In<Rows3d>& tnorm, double radius, const Rows3d& out, Stream stream) {
            require(facing.shape(0) == points.shape(0) && out.shape(0) == points.shape(0),
                    "disc_normals: facing and out must be per point");
            require(tnorm.shape(0) == verts.shape(0),
                    "disc_normals: verts and tnorm must be per triangle");
            launch_disc_normals(points.data(), facing.data(), verts.data(), tnorm.data(), radius,
                                out.data(), extent(points), extent(verts), stream);
        },
        native_call, dev("points"), dev("facing"), dev("verts"), dev("tnorm"), nb::arg("radius"),
        dev("out"), nb::arg("stream"),
        "out (P, 3): the area-weighted normals of the scalp triangles facing along each point's "
        "direction whose closest point to it lies within radius, summed in a fixed order.");

    nb::class_<Scalp>(m, "Scalp", "The scalp's triangles and the grid that finds those near.")
        .def(
            "__init__",
            [](Scalp* self, const In<TriVerts>& tris, const In<Rows4f>& sphere,
               const In<i32_1d>& cell_ptr, const std::array<float, 3>& low, float size,
               const std::array<int, 3>& shape, float max_radius) {
                require(sphere.shape(0) == tris.shape(0) &&
                            static_cast<std::int64_t>(cell_ptr.shape(0)) ==
                                static_cast<std::int64_t>(shape[0]) * shape[1] * shape[2] + 1,
                        "Scalp: needs a sphere per triangle and an offset per cell");
                new (self) Scalp{rows<float3>(tris),
                                 extent(tris),
                                 rows<float4>(sphere),
                                 cell_ptr.data(),
                                 {low[0], low[1], low[2]},
                                 size,
                                 {shape[0], shape[1], shape[2]},
                                 max_radius};
            },
            dev("tris"), dev("sphere"), dev("cell_ptr"), nb::arg("low"), nb::arg("size"),
            nb::arg("shape"), nb::arg("max_radius"), nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>(),
            nb::keep_alive<1, 4>(),
            "tris (T, 3, 3) in the order of the cells of side size from low that hold their "
            "centroids, sphere (T, 4) their centroids and radii, cell_ptr where each cell's "
            "start.");

    m.def(
        "contact_map",
        [](const Scalp& scalp, const std::array<float, 12>& to_map, float step, float clearance,
           const f32_2d& height, Stream stream) {
            require(height.shape(0) <= height.shape(1) && step > 0.0f,
                    "contact_map: height must hold a square lattice in padded rows");
            launch_contact_map(scalp, to_map, extent(height), extent(height, 1), step, clearance,
                               height.data(), stream);
        },
        native_call, nb::arg("scalp"), nb::arg("to_map"), nb::arg("step"), nb::arg("clearance"),
        dev("height"), nb::arg("stream"),
        "Raises height, (n, pitch) starting at NO_SCALP, to the highest point along the press axis "
        "within clearance of the scalp at each node of an n by n lattice about it; to_map takes "
        "the head's frame to the map's.");
    m.attr("NO_SCALP") = kNoScalp;

    nb::class_<MapView>(m, "MapView", "A contact map as the pose kernels read it.")
        .def(nb::init<cudaTextureObject_t, float, float, float>(), nb::arg("height"),
             nb::arg("inv"), nb::arg("mid"), nb::arg("normal_mm"),
             "height is a texture object that interpolates the map, x mm from the press axis at "
             "coordinate inv x + mid. A pose's tilt is from the scalp's normal over a disc of "
             "radius normal_mm, or from the press axis where that is 0.");

    nb::class_<ContactPoints>(m, "ContactPoints", "A coil's contact points.")
        .def(
            "__init__",
            [](ContactPoints* self, const In<Rows4f>& at) {
                new (self) ContactPoints{rows<float4>(at), extent(at)};
            },
            dev("at"), nb::keep_alive<1, 2>(),
            "at (N, 4) holds the points in mm in the coil's frame; the last column is not read.");

    m.def(
        "contact_pose",
        [](const In<Dev<float, -1, 5>>& params, const MapView& map, const ContactPoints& points,
           const Affines& out, Stream stream) {
            require(out.shape(0) == params.shape(0), "contact_pose: out must be per pose");
            launch_contact_pose(params.data(), extent(params), map, points, rows<float4>(out),
                                stream);
        },
        native_call, dev("params"), nb::arg("map"), nb::arg("points"), dev("out"),
        nb::arg("stream"),
        "Where poses (P, 5) = (u, v, theta, a, b) of a coil with these contact points rest: out "
        "(P, 3, 4) takes its frame to the map's, NaN where the pose cannot rest.");

    m.attr("TREE_DEPTH") = kTreeDepth;
    m.attr("TREE_EQUIVALENTS") = kTreeEquivalents;
    m.attr("CLUSTER_SIZE") = kClusterSize;
    m.attr("LATTICE_BLOCK") = kLatticeBlock;
    m.def("tree_record_floats", &tree_record_floats, nb::arg("n_dir"),
          "Floats per record of a source tree with n_dir weight sets.");
    m.def("field_node_floats", &field_node_floats, nb::arg("n_dir"),
          "Floats per field lattice node with n_dir weight sets.");

    m.def(
        "tree_equivalents",
        [](const In<i32_1d>& cells, const In<Rows4f>& box, const In<Rows4i>& link,
           const f32_2d& rec, int n_dir, Stream stream) {
            launch_tree_equivalents(cells.data(), extent(cells), source_tree(box, link, rec, n_dir),
                                    rec.data(), n_dir, stream);
        },
        native_call, dev("cells"), dev("box"), dev("link"), dev("rec"), nb::arg("n_dir"),
        nb::arg("stream"),
        "The Chebyshev equivalents of cells whose children's records are in rec.");

    m.def(
        "dipole_functional",
        [](const In<Rows4f>& box, const In<Rows4i>& link, const In<f32_2d>& rec,
           float theta, const In<Rows3f>& pos, const In<Rows3f>& mom, const In<i32_1d>& ptr,
           const In<Rows4f>& spheres, const In<Affines>& frames, const f32_3d& out,
           Stream stream) {
            const int n_dir = extent(out, 2);
            require(mom.shape(0) == pos.shape(0) && ptr.shape(0) == spheres.shape(0) + 1,
                    "dipole_functional: the coil's arrays do not match");
            require(out.shape(0) == frames.shape(0) && out.shape(1) == spheres.shape(0),
                    "dipole_functional: out must be (frames, clusters, directions)");
            const DipoleClusters coil{rows<float3>(pos), rows<float3>(mom), ptr.data(),
                                      rows<float4>(spheres), extent(spheres)};
            launch_dipole_functional(source_tree(box, link, rec, n_dir), theta, coil,
                                     rows<float4>(frames), extent(frames), out.data(), n_dir,
                                     stream);
        },
        native_call, dev("box"), dev("link"), dev("rec"), nb::arg("theta"), dev("pos"), dev("mom"),
        dev("ptr"), dev("spheres"), dev("frames"), dev("out"), nb::arg("stream"),
        "What each cluster of dipoles adds to the target functional at frames (F, 3, 4), coil to "
        "mm about the tree's centre. Cluster c is [ptr[c], ptr[c + 1]), at most CLUSTER_SIZE "
        "dipoles inside spheres[c] = (centre, radius).");

    m.def(
        "lattice_sample",
        [](const In<Rows4f>& box, const In<Rows4i>& link, const In<f32_2d>& rec,
           float theta, const u8_1d& need, const In<FieldLevels>& levels, int n_blocks,
           const std::array<float, 12>& to_tree, const f32_2d& q, const f32_2d& fine, int n_dir,
           Stream stream) {
            require(q.shape(0) == need.shape(0) && extent(q, 1) == field_node_floats(n_dir) &&
                        extent(fine, 1) == field_node_floats(n_dir),
                    "lattice_sample: need, q and fine must hold the lattices' nodes");
            launch_lattice_sample(source_tree(box, link, rec, n_dir), theta, need.data(),
                                  static_cast<std::int64_t>(need.shape(0)),
                                  rows<FieldLevel>(levels), extent(levels), n_blocks, to_tree,
                                  q.data(), fine.data(), n_dir, stream);
        },
        native_call, dev("box"), dev("link"), dev("rec"), nb::arg("theta"), dev("need"),
        dev("levels"), nb::arg("n_blocks"), nb::arg("to_tree"), dev("q"), dev("fine"),
        nb::arg("n_dir"), nb::arg("stream"),
        "Fill the field lattices q and their refinements fine wherever the cells marked in need "
        "are read, and clear need. to_tree holds the rows of the affine from the lattices' frame "
        "to mm about the tree's centre.");

    m.attr("EVOLVE_RUN_WORDS") = kEvolveRunWords;
    nb::class_<EvolveSettings>(m, "EvolveSettings", "How a search's runs draw and stop.")
        .def(nb::init<int, float, float, float, float, float, float, int, unsigned, unsigned>(),
             nb::kw_only(), nb::arg("population"), nb::arg("lever"), nb::arg("cap"),
             nb::arg("window"), nb::arg("hx"), nb::arg("hy"), nb::arg("stop_width"),
             nb::arg("max_gen"), nb::arg("seed"), nb::arg("search"));

    m.def(
        "contact_evolve",
        [](const Dev<int32_t, -1, kEvolveRunWords>& runs, const EvolveSettings& settings,
           const MapView& map, const ContactPoints& points, const In<Rows3f>& dip_pos,
           const In<Rows3f>& dip_mom, const In<FieldLevels>& levels, float r0,
           const In<f32_2d>& fine, const u8_1d& need, int n_dir, float didt, int n_gen,
           Stream stream) {
            require(dip_mom.shape(0) == dip_pos.shape(0) &&
                        extent(fine, 1) == field_node_floats(n_dir),
                    "contact_evolve: shape mismatch");
            const CoilField field{rows<float3>(dip_pos),    rows<float3>(dip_mom), extent(dip_pos),
                                  rows<FieldLevel>(levels), extent(levels),        r0,
                                  fine.data(),              need.data(),           didt};
            launch_contact_evolve(rows<EvolveRun>(runs), extent(runs), settings, map, points, field,
                                  n_dir, n_gen, stream);
        },
        native_call, dev("runs"), nb::arg("settings"), nb::arg("map"), nb::arg("points"),
        dev("dip_pos"), dev("dip_mom"), dev("levels"), nb::arg("r0"), dev("fine"), dev("need"),
        nb::arg("n_dir"), nb::arg("didt"), nb::arg("n_gen"), nb::arg("stream"),
        "n_gen CMA-ES generations in place for each live run, a run packed as EVOLVE_RUN_WORDS "
        "words. A run that reads an unsampled node marks its cell in need and waits.");

    m.def(
        "adjoint_records",
        [](const In<f64_2d>& lam, const In<Tets>& tet_nodes, const In<TetGradf>& g,
           const In<f32_1d>& neg_vc, const In<i32_1d>& elem, const In<f32_1d>& alpha,
           const In<Rows3f>& dirs, const In<i32_1d>& ptr, const In<i32_1d>& idx,
           const In<i32_1d>& order, const In<Rows3f>& src, const f32_2d& rec, Stream stream) {
            const int n_dir = extent(lam, 1);
            const std::size_t n_tet = tet_nodes.shape(0);
            const std::size_t n_src = order.shape(0);
            require(g.shape(0) == n_tet && neg_vc.shape(0) == n_tet &&
                        alpha.shape(0) == elem.shape(0) && extent(dirs) == n_dir &&
                        ptr.shape(0) == lam.shape(0) + 1 && src.shape(0) == n_src &&
                        rec.shape(0) >= n_src && extent(rec, 1) == tree_record_floats(n_dir),
                    "adjoint_records: shape mismatch");
            launch_adjoint_records(lam.data(), rows<int4>(tet_nodes), rows<float3>(g),
                                   neg_vc.data(), narrow(n_tet), elem.data(), alpha.data(),
                                   extent(elem), rows<float3>(dirs), ptr.data(), idx.data(),
                                   order.data(), rows<float3>(src), narrow(n_src), rec.data(),
                                   n_dir, stream);
        },
        native_call, dev("lam"), dev("tet_nodes"), dev("g"), dev("neg_vc"), dev("elem"),
        dev("alpha"), dev("dirs"), dev("ptr"), dev("idx"), dev("order"), dev("src"), dev("rec"),
        nb::arg("stream"),
        "The sources of the adjoint potentials lam (n_nodes, D): record p is node order[p] at "
        "src[p], with the target's own weights alpha at elem along dirs.");

    m.def(
        "casing_push",
        [](const Scalp& scalp, const In<TriVerts>& casing,
           const In<Affines>& poses, double clearance, float reach, Stream stream) {
            const PosedCasing posed{rows<float3>(casing), extent(casing), rows<float4>(poses),
                                    extent(poses)};
            return launch_casing_push(scalp, posed, clearance, reach, stream);
        },
        native_call, nb::arg("scalp"), dev("casing"), dev("poses"), nb::arg("clearance"),
        nb::arg("reach"), nb::arg("stream"),
        "For each pose (P, 3, 4) of the casing triangles, their least distance to the scalp, inf "
        "past reach, and the shortest translation that to first order moves every pair of "
        "triangles within reach at least clearance apart.");

    m.def(
        "casing_distance",
        [](const Scalp& scalp, const In<TriVerts>& casing,
           const In<Affines>& poses, const f32_1d& within, Stream stream) {
            require(within.shape(0) == poses.shape(0), "casing_distance: within must be per pose");
            const PosedCasing posed{rows<float3>(casing), extent(casing), rows<float4>(poses),
                                    extent(poses)};
            launch_casing_distance(scalp, posed, within.data(), stream);
        },
        native_call, nb::arg("scalp"), dev("casing"), dev("poses"), dev("within"),
        nb::arg("stream"),
        "Lowers within (P,) to each pose's least distance from the casing triangles to the scalp "
        "where that is less.");
}
