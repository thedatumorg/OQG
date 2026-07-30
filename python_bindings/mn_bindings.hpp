#include <iostream>
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <thread>
#include <atomic>
#include <stdlib.h>
#include <assert.h>
#include <filesystem>
#include <cmath>
#include <immintrin.h>   // _mm_malloc/_mm_free
#include <cblas.h>
#include <stdexcept>
#include <cstddef>
#include "oqg_multi.h"



namespace py = pybind11;
using namespace pybind11::literals;  // needed to bring in _a literal

/*
This file is developed based on https://github.com/nmslib/hnswlib/.
We provide extra support here for 8-bit PQ and 16-bit distance accumulation.
*/


template<class Function>
inline void ParallelFor(size_t start, size_t end, size_t numThreads, Function fn) {
    if (numThreads <= 0) {
        numThreads = std::thread::hardware_concurrency();
    }

    if (numThreads == 1) {
        for (size_t id = start; id < end; id++) {
            fn(id, 0);
        }
    } else {
        std::vector<std::thread> threads;
        std::atomic<size_t> current(start);

        // keep track of exceptions in threads
        // https://stackoverflow.com/a/32428427/1713196
        std::exception_ptr lastException = nullptr;
        std::mutex lastExceptMutex;

        for (size_t threadId = 0; threadId < numThreads; ++threadId) {
            threads.push_back(std::thread([&, threadId] {
                while (true) {
                    size_t id = current.fetch_add(1);

                    if (id >= end) {
                        break;
                    }

                    try {
                        fn(id, threadId);
                    } catch (...) {
                        std::unique_lock<std::mutex> lastExcepLock(lastExceptMutex);
                        lastException = std::current_exception();
                        /*
                         * This will work even when current is the largest value that
                         * size_t can fit, because fetch_add returns the previous value
                         * before the increment (what will result in overflow
                         * and produce 0 instead of current + 1).
                         */
                        current = end;
                        break;
                    }
                }
            }));
        }
        for (auto &thread : threads) {
            thread.join();
        }
        if (lastException) {
            std::rethrow_exception(lastException);
        }
    }
}


inline void assert_true(bool expr, const std::string & msg) {
    if (expr == false) throw std::runtime_error("Unpickle Error: " + msg);
    return;
}


inline void get_input_array_shapes(const py::buffer_info& buffer, size_t* rows, size_t* features) {
    if (buffer.ndim != 2 && buffer.ndim != 1) {
        char msg[256];
        snprintf(msg, sizeof(msg),
            "Input vector data wrong shape. Number of dimensions %d. Data must be a 1D or 2D array.",
            buffer.ndim);
        throw std::runtime_error(msg);
    }
    if (buffer.ndim == 2) {
        *rows = buffer.shape[0];
        *features = buffer.shape[1];
    } else {
        *rows = 1;
        *features = buffer.shape[0];
    }
}

inline std::vector<size_t> get_input_ids_and_check_shapes(const py::object& ids_, size_t feature_rows) {
    std::vector<size_t> ids;
    if (!ids_.is_none()) {
        py::array_t < size_t, py::array::c_style | py::array::forcecast > items(ids_);
        auto ids_numpy = items.request();
        // check shapes
        if (!((ids_numpy.ndim == 1 && ids_numpy.shape[0] == feature_rows) ||
              (ids_numpy.ndim == 0 && feature_rows == 1))) {
            char msg[256];
            snprintf(msg, sizeof(msg),
                "The input label shape %d does not match the input data vector shape %d",
                ids_numpy.ndim, feature_rows);
            throw std::runtime_error(msg);
        }
        // extract data
        if (ids_numpy.ndim == 1) {
            std::vector<size_t> ids1(ids_numpy.shape[0]);
            for (size_t i = 0; i < ids1.size(); i++) {
                ids1[i] = items.data()[i];
            }
            ids.swap(ids1);
        } else if (ids_numpy.ndim == 0) {
            ids.push_back(*items.data());
        }
    }

    return ids;
}

inline std::filesystem::path canon_path(const py::object& any_path) {
    py::object fspath = py::module::import("os").attr("fspath")(any_path);
    std::string s = py::cast<std::string>(fspath);
    return std::filesystem::path(s);
}




class MNGGIndex {
public:
    using dist_t = float;
    using id_t   = unsigned int;
    constexpr static size_t numCentroids = 256;
    constexpr static size_t batchSize    = 64;
    constexpr static size_t numLevel0Edges = 16;

private:
    template<size_t NumSubspaces, size_t dim>
    struct Impl {
        gg::MultiNodesOQG<batchSize, numCentroids, NumSubspaces, dim, numLevel0Edges> hnsw;

        Impl(size_t M, size_t efConstruction) : hnsw(efConstruction, M) {}
        Impl() : hnsw(1, 1) {} 


        void save(const std::filesystem::path& path) {
            std::ofstream ofs(path, std::ios::binary);
            if (!ofs.is_open()) {
                throw std::runtime_error("BatchIndex::save: failed to open file for writing: " + path.string());
            }
            try { hnsw.save(ofs); } catch (...) { ofs.close(); throw; }
            ofs.close();
            if (!ofs) {
                throw std::runtime_error("BatchIndex::save: write failed (stream error) for: " + path.string());
            }
        }

        void load(const std::filesystem::path& path) {
            std::ifstream ifs(path, std::ios::binary);
            if (!ifs.is_open()) {
                throw std::runtime_error("BatchIndex::load: failed to open file for reading: " + path.string());
            }
            try { hnsw.load(ifs); } catch (...) { ifs.close(); throw; }
            ifs.close();
            if (!ifs) {
                throw std::runtime_error("BatchIndex::load: read failed (stream error) for: " + path.string());
            }
        }

        void setRawVectors(const dist_t* ptr) { hnsw.setRawVectors(ptr); }

        size_t addPoints(py::object pqCentroids, py::object pqCodes, size_t numVectors,
                       py::object rawVectors, py::object toExternalID)
        {
            auto pqCentroids_c = py::array_t<dist_t,  py::array::c_style | py::array::forcecast>(pqCentroids);
            auto pqCodes_c     = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>(pqCodes);
            auto rawVectors_c  = py::array_t<dist_t,  py::array::c_style | py::array::forcecast>(rawVectors);

            auto ids_i64 = py::array_t<long long, py::array::c_style | py::array::forcecast>(toExternalID);
            if (ids_i64.ndim() != 1)
                throw std::invalid_argument("toExternalID must be 1-D");

            std::vector<id_t> id_vec;
            id_vec.reserve(static_cast<size_t>(ids_i64.shape(0)));
            const long long* id_src = ids_i64.data();
            for (ssize_t i = 0; i < ids_i64.shape(0); ++i) {
                long long v = id_src[i];
                if (v < 0) throw std::invalid_argument("toExternalID contains negative values");
                id_vec.push_back(static_cast<id_t>(v));
            }

            return hnsw.addPoints(
                pqCentroids_c.data(),
                pqCodes_c.data(),
                numVectors,
                rawVectors_c.data(),
                id_vec
            );
        }



        static inline float* rotate(
            const float* oQuery,   // (numQuery, dim) row-major
            const float* rotT,     // (dim, dim) row-major, already transposed
            const ssize_t numQuery,
            float *rotatedQueries
        ) {
            if (!oQuery || !rotT) throw std::runtime_error("null pointer input.");
            if (numQuery <= 0 || dim <= 0) throw std::runtime_error("invalid shape.");

            cblas_sgemm(
                CblasColMajor,
                CblasNoTrans, CblasNoTrans,
                dim,                // M  (rows of C_col)  = dim
                numQuery,           // N  (cols of C_col)  = numQuery
                dim,                // K
                1.0f,
                rotT, dim,          // A_col = rotT interpreted as ColMajor => actually rotT^T
                oQuery, dim,        // B_col = oQuery interpreted as ColMajor => actually oQuery^T
                0.0f,
                rotatedQueries, dim // C_col written as ColMajor (dim x numQuery)
            );

            return rotatedQueries;
        }


        py::tuple searchKNNPQ(py::object rot, py::array oQueries, size_t efSearch, size_t k, size_t numRefine)
        {
            auto oQ = py::array_t<dist_t, py::array::c_style | py::array::forcecast>(oQueries);
            if (oQ.ndim() != 2) throw std::invalid_argument("queries must be a 2-D numpy array");

            py::array_t<dist_t, py::array::c_style | py::array::forcecast> R;
            if(!rot.is_none()) {
                R = py::array_t<dist_t, py::array::c_style | py::array::forcecast>(rot);
            }

            const ssize_t n = oQ.shape(0), d = oQ.shape(1);
            py::array_t<unsigned int> out({n, static_cast<ssize_t>(k)});
            auto O = out.mutable_unchecked<2>();
            const float* Q = reinterpret_cast<float*>(
                _mm_malloc(static_cast<size_t>(n) * static_cast<size_t>(dim) * sizeof(float), 64)
            );

            double latency = 0.0;
            auto t0 = std::chrono::steady_clock::now();
            if(!rot.is_none()) {
                rotate(oQ.data(), R.data(), n, const_cast<float*>(Q));
            } else {
                _mm_free(const_cast<float*>(Q));
                Q = oQ.data();
            }

            auto t2 = std::chrono::steady_clock::now();
            double rotLatency = std::chrono::duration<double>(t2 - t0).count();

            
            for (ssize_t i = 0; i < n; ++i) {
                const void* qi  = static_cast<const void*>(Q + i * d);
                const void* oqi = static_cast<const void*>(oQ.data() + i * d);
                auto ans = hnsw.searchKNNPQ(qi, oqi, efSearch, k, numRefine);
                for (size_t j = 0; j < k; ++j) {
                    unsigned int v = (j < ans.size()) ? ans[j].vecID : 0;
                    O(i, j) = v;
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            latency = std::chrono::duration<double>(t1 - t0).count();
            return py::make_tuple(out, latency);
        }

        py::tuple searchKNNPQ16(py::object rot, py::array oQueries, size_t efSearch, size_t k, size_t numRefine)
        {
            auto oQ = py::array_t<dist_t, py::array::c_style | py::array::forcecast>(oQueries);
            if (oQ.ndim() != 2) throw std::invalid_argument("queries must be a 2-D numpy array");

            py::array_t<dist_t, py::array::c_style | py::array::forcecast> R;
            if(!rot.is_none()) {
                R = py::array_t<dist_t, py::array::c_style | py::array::forcecast>(rot);
            }

            const ssize_t n = oQ.shape(0), d = oQ.shape(1);
            py::array_t<unsigned int> out({n, static_cast<ssize_t>(k)});
            auto O = out.mutable_unchecked<2>();
            const float* Q = reinterpret_cast<float*>(
                _mm_malloc(static_cast<size_t>(n) * static_cast<size_t>(dim) * sizeof(float), 64)
            );

            double latency = 0.0;
            auto t0 = std::chrono::steady_clock::now();
            if(!rot.is_none()) {
                rotate(oQ.data(), R.data(), n, const_cast<float*>(Q));
            } else {
                _mm_free(const_cast<float*>(Q));
                Q = oQ.data();
            }

            auto t2 = std::chrono::steady_clock::now();
            double rotLatency = std::chrono::duration<double>(t2 - t0).count();

            
            for (ssize_t i = 0; i < n; ++i) {
                const void* qi  = static_cast<const void*>(Q + i * d);
                const void* oqi = static_cast<const void*>(oQ.data() + i * d);
                auto ans = hnsw.searchKNNPQ16(qi, oqi, efSearch, k, numRefine);
                for (size_t j = 0; j < k; ++j) {
                    unsigned int v = (j < ans.size()) ? ans[j].vecID : 0;
                    O(i, j) = v;
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            latency = std::chrono::duration<double>(t1 - t0).count();

            if constexpr (gg::timing){
                puts("Warning: Enable timing will introduce much overhead");
                printf("Total Latency is %lf secs\n", latency);
                printf("Rotation Latency is %lf secs\n", rotLatency);
                printf("16UKernal Latency is %lf secs\n", gg::kernal16Latency / (1e9));
                printf("LUT Construction latency is %lf secs\n", hnsw.lutLatency / (1e9));
                printf("Exact LUT Construction latency is %lf secs\n", hnsw.lutConsLatency / (1e9));
            }

            return py::make_tuple(out, latency);
        }

        py::tuple searchKNN(py::array oQueries, size_t efSearch, size_t k)
        {
            auto oQ = py::array_t<dist_t, py::array::c_style | py::array::forcecast>(oQueries);
            if (oQ.ndim() != 2) throw std::invalid_argument("queries must be a 2-D numpy array");

            const ssize_t n = oQ.shape(0), d = oQ.shape(1);
            py::array_t<unsigned int> out({n, static_cast<ssize_t>(k)});
            auto O = out.mutable_unchecked<2>();

            double latency = 0.0;
            auto t0 = std::chrono::steady_clock::now();
            for (ssize_t i = 0; i < n; ++i) {
                const void* oqi = static_cast<const void*>(oQ.data() + i * d);
                auto ans = hnsw.searchKNN(oqi, efSearch, k);
                for (size_t j = 0; j < k; ++j) {
                    unsigned int v = (j < ans.size()) ? ans[j].vecID : 0;
                    O(i, j) = v;
                }
            }
            auto t1 = std::chrono::steady_clock::now();
            latency = std::chrono::duration<double>(t1 - t0).count();
            return py::make_tuple(out, latency);
        }
    };


    using AnyImpl = std::variant<
        Impl<3,51>, Impl<4,68>, Impl<6,54>, Impl<6,96>, Impl<6,102>, Impl<8,72>, Impl<8,128>, Impl<8,192>, Impl<8,304>, Impl<8,784>, Impl<9,153>, Impl<12,96>, Impl<12,108>, Impl<12,132>, Impl<12,192>, Impl<12,264>, Impl<12,516>, Impl<13,52>, Impl<13,104>, Impl<13,208>, Impl<16,64>, Impl<16,80>, Impl<16,128>, Impl<16,256>, Impl<16,512>, Impl<16,768>, Impl<16,4096>, Impl<19,57>, Impl<19,152>, Impl<19,304>, Impl<20,100>, Impl<20,140>, Impl<20,200>, Impl<20,260>, Impl<20,780>, Impl<20,1040>, Impl<24,72>, Impl<24,96>, Impl<24,120>, Impl<24,168>, Impl<24,192>, Impl<24,264>, Impl<24,384>, Impl<24,432>, Impl<24,2064>, Impl<25,100>, Impl<25,200>, Impl<26,442>, Impl<28,280>, Impl<28,392>, Impl<28,784>, Impl<28,1372>, Impl<31,527>, Impl<32,96>, Impl<32,128>, Impl<32,256>, Impl<32,512>, Impl<36,108>, Impl<36,288>, Impl<36,396>, Impl<38,114>, Impl<38,152>, Impl<38,304>, Impl<40,160>, Impl<40,320>, Impl<48,144>, Impl<48,192>, Impl<48,384>, Impl<48,768>, Impl<48,960>, Impl<49,784>, Impl<50,200>, Impl<52,104>, Impl<52,260>, Impl<53,424>, Impl<56,168>, Impl<56,280>, Impl<60,180>, Impl<60,960>, Impl<63,504>, Impl<64,256>, Impl<64,320>, Impl<64,512>, Impl<64,1024>, Impl<68,204>, Impl<68,272>, Impl<68,544>, Impl<72,216>, Impl<75,225>, Impl<75,300>, Impl<86,1376>, Impl<96,288>, Impl<96,384>, Impl<96,768>, Impl<98,784>, Impl<105,420>, Impl<113,339>, Impl<120,960>, Impl<125,500>, Impl<128,512>, Impl<128,1024>, Impl<128,2048>, Impl<144,432>, Impl<158,474>, Impl<171,1539>, Impl<188,564>, Impl<192,576>, Impl<192,768>, Impl<196,784>, Impl<240,960>, Impl<256,1024>, Impl<256,2048>, Impl<256,4096>, Impl<288,864>, Impl<294,882>, Impl<342,1710>, Impl<360,1080>, Impl<384,1152>, Impl<512,1024>, Impl<512,2048>, Impl<512,4096>, Impl<513,1539>, Impl<768,2304>, Impl<1024,1024>, Impl<1024,4096>, Impl<1536,4608>
    >;

    AnyImpl impl;

    static AnyImpl makeImpl(size_t dim, size_t numSubspaces, size_t M, size_t efC) {
        switch (numSubspaces) {
            case 3:
                if (dim == 51) return AnyImpl{std::in_place_type<Impl<3,51>>, M, efC};
                break;
            case 4:
                if (dim == 68) return AnyImpl{std::in_place_type<Impl<4,68>>, M, efC};
                break;
            case 6:
                if (dim == 54) return AnyImpl{std::in_place_type<Impl<6,54>>, M, efC};
                if (dim == 96) return AnyImpl{std::in_place_type<Impl<6,96>>, M, efC};
                if (dim == 102) return AnyImpl{std::in_place_type<Impl<6,102>>, M, efC};
                break;
            case 8:
                if (dim == 72) return AnyImpl{std::in_place_type<Impl<8,72>>, M, efC};
                if (dim == 128) return AnyImpl{std::in_place_type<Impl<8,128>>, M, efC};
                if (dim == 192) return AnyImpl{std::in_place_type<Impl<8,192>>, M, efC};
                if (dim == 304) return AnyImpl{std::in_place_type<Impl<8,304>>, M, efC};
                if (dim == 784) return AnyImpl{std::in_place_type<Impl<8,784>>, M, efC};
                break;
            case 9:
                if (dim == 153) return AnyImpl{std::in_place_type<Impl<9,153>>, M, efC};
                break;
            case 12:
                if (dim == 96) return AnyImpl{std::in_place_type<Impl<12,96>>, M, efC};
                if (dim == 108) return AnyImpl{std::in_place_type<Impl<12,108>>, M, efC};
                if (dim == 132) return AnyImpl{std::in_place_type<Impl<12,132>>, M, efC};
                if (dim == 192) return AnyImpl{std::in_place_type<Impl<12,192>>, M, efC};
                if (dim == 264) return AnyImpl{std::in_place_type<Impl<12,264>>, M, efC};
                if (dim == 516) return AnyImpl{std::in_place_type<Impl<12,516>>, M, efC};
                break;
            case 13:
                if (dim == 52) return AnyImpl{std::in_place_type<Impl<13,52>>, M, efC};
                if (dim == 104) return AnyImpl{std::in_place_type<Impl<13,104>>, M, efC};
                if (dim == 208) return AnyImpl{std::in_place_type<Impl<13,208>>, M, efC};
                break;
            case 16:
                if (dim == 64) return AnyImpl{std::in_place_type<Impl<16,64>>, M, efC};
                if (dim == 80) return AnyImpl{std::in_place_type<Impl<16,80>>, M, efC};
                if (dim == 128) return AnyImpl{std::in_place_type<Impl<16,128>>, M, efC};
                if (dim == 256) return AnyImpl{std::in_place_type<Impl<16,256>>, M, efC};
                if (dim == 512) return AnyImpl{std::in_place_type<Impl<16,512>>, M, efC};
                if (dim == 768) return AnyImpl{std::in_place_type<Impl<16,768>>, M, efC};
                if (dim == 4096) return AnyImpl{std::in_place_type<Impl<16,4096>>, M, efC};
                break;
            case 19:
                if (dim == 57) return AnyImpl{std::in_place_type<Impl<19,57>>, M, efC};
                if (dim == 152) return AnyImpl{std::in_place_type<Impl<19,152>>, M, efC};
                if (dim == 304) return AnyImpl{std::in_place_type<Impl<19,304>>, M, efC};
                break;
            case 20:
                if (dim == 100) return AnyImpl{std::in_place_type<Impl<20,100>>, M, efC};
                if (dim == 140) return AnyImpl{std::in_place_type<Impl<20,140>>, M, efC};
                if (dim == 200) return AnyImpl{std::in_place_type<Impl<20,200>>, M, efC};
                if (dim == 260) return AnyImpl{std::in_place_type<Impl<20,260>>, M, efC};
                if (dim == 780) return AnyImpl{std::in_place_type<Impl<20,780>>, M, efC};
                if (dim == 1040) return AnyImpl{std::in_place_type<Impl<20,1040>>, M, efC};
                break;
            case 24:
                if (dim == 72) return AnyImpl{std::in_place_type<Impl<24,72>>, M, efC};
                if (dim == 96) return AnyImpl{std::in_place_type<Impl<24,96>>, M, efC};
                if (dim == 120) return AnyImpl{std::in_place_type<Impl<24,120>>, M, efC};
                if (dim == 168) return AnyImpl{std::in_place_type<Impl<24,168>>, M, efC};
                if (dim == 192) return AnyImpl{std::in_place_type<Impl<24,192>>, M, efC};
                if (dim == 264) return AnyImpl{std::in_place_type<Impl<24,264>>, M, efC};
                if (dim == 384) return AnyImpl{std::in_place_type<Impl<24,384>>, M, efC};
                if (dim == 432) return AnyImpl{std::in_place_type<Impl<24,432>>, M, efC};
                if (dim == 2064) return AnyImpl{std::in_place_type<Impl<24,2064>>, M, efC};
                break;
            case 25:
                if (dim == 100) return AnyImpl{std::in_place_type<Impl<25,100>>, M, efC};
                if (dim == 200) return AnyImpl{std::in_place_type<Impl<25,200>>, M, efC};
                break;
            case 26:
                if (dim == 442) return AnyImpl{std::in_place_type<Impl<26,442>>, M, efC};
                break;
            case 28:
                if (dim == 280) return AnyImpl{std::in_place_type<Impl<28,280>>, M, efC};
                if (dim == 392) return AnyImpl{std::in_place_type<Impl<28,392>>, M, efC};
                if (dim == 784) return AnyImpl{std::in_place_type<Impl<28,784>>, M, efC};
                if (dim == 1372) return AnyImpl{std::in_place_type<Impl<28,1372>>, M, efC};
                break;
            case 31:
                if (dim == 527) return AnyImpl{std::in_place_type<Impl<31,527>>, M, efC};
                break;
            case 32:
                if (dim == 96) return AnyImpl{std::in_place_type<Impl<32,96>>, M, efC};
                if (dim == 128) return AnyImpl{std::in_place_type<Impl<32,128>>, M, efC};
                if (dim == 256) return AnyImpl{std::in_place_type<Impl<32,256>>, M, efC};
                if (dim == 512) return AnyImpl{std::in_place_type<Impl<32,512>>, M, efC};
                break;
            case 36:
                if (dim == 108) return AnyImpl{std::in_place_type<Impl<36,108>>, M, efC};
                if (dim == 288) return AnyImpl{std::in_place_type<Impl<36,288>>, M, efC};
                if (dim == 396) return AnyImpl{std::in_place_type<Impl<36,396>>, M, efC};
                break;
            case 38:
                if (dim == 114) return AnyImpl{std::in_place_type<Impl<38,114>>, M, efC};
                if (dim == 152) return AnyImpl{std::in_place_type<Impl<38,152>>, M, efC};
                if (dim == 304) return AnyImpl{std::in_place_type<Impl<38,304>>, M, efC};
                break;
            case 40:
                if (dim == 160) return AnyImpl{std::in_place_type<Impl<40,160>>, M, efC};
                if (dim == 320) return AnyImpl{std::in_place_type<Impl<40,320>>, M, efC};
                break;
            case 48:
                if (dim == 144) return AnyImpl{std::in_place_type<Impl<48,144>>, M, efC};
                if (dim == 192) return AnyImpl{std::in_place_type<Impl<48,192>>, M, efC};
                if (dim == 384) return AnyImpl{std::in_place_type<Impl<48,384>>, M, efC};
                if (dim == 768) return AnyImpl{std::in_place_type<Impl<48,768>>, M, efC};
                if (dim == 960) return AnyImpl{std::in_place_type<Impl<48,960>>, M, efC};
                break;
            case 49:
                if (dim == 784) return AnyImpl{std::in_place_type<Impl<49,784>>, M, efC};
                break;
            case 50:
                if (dim == 200) return AnyImpl{std::in_place_type<Impl<50,200>>, M, efC};
                break;
            case 52:
                if (dim == 104) return AnyImpl{std::in_place_type<Impl<52,104>>, M, efC};
                if (dim == 260) return AnyImpl{std::in_place_type<Impl<52,260>>, M, efC};
                break;
            case 53:
                if (dim == 424) return AnyImpl{std::in_place_type<Impl<53,424>>, M, efC};
                break;
            case 56:
                if (dim == 168) return AnyImpl{std::in_place_type<Impl<56,168>>, M, efC};
                if (dim == 280) return AnyImpl{std::in_place_type<Impl<56,280>>, M, efC};
                break;
            case 60:
                if (dim == 180) return AnyImpl{std::in_place_type<Impl<60,180>>, M, efC};
                if (dim == 960) return AnyImpl{std::in_place_type<Impl<60,960>>, M, efC};
                break;
            case 63:
                if (dim == 504) return AnyImpl{std::in_place_type<Impl<63,504>>, M, efC};
                break;
            case 64:
                if (dim == 256) return AnyImpl{std::in_place_type<Impl<64,256>>, M, efC};
                if (dim == 320) return AnyImpl{std::in_place_type<Impl<64,320>>, M, efC};
                if (dim == 512) return AnyImpl{std::in_place_type<Impl<64,512>>, M, efC};
                if (dim == 1024) return AnyImpl{std::in_place_type<Impl<64,1024>>, M, efC};
                break;
            case 68:
                if (dim == 204) return AnyImpl{std::in_place_type<Impl<68,204>>, M, efC};
                if (dim == 272) return AnyImpl{std::in_place_type<Impl<68,272>>, M, efC};
                if (dim == 544) return AnyImpl{std::in_place_type<Impl<68,544>>, M, efC};
                break;
            case 72:
                if (dim == 216) return AnyImpl{std::in_place_type<Impl<72,216>>, M, efC};
                break;
            case 75:
                if (dim == 225) return AnyImpl{std::in_place_type<Impl<75,225>>, M, efC};
                if (dim == 300) return AnyImpl{std::in_place_type<Impl<75,300>>, M, efC};
                break;
            case 86:
                if (dim == 1376) return AnyImpl{std::in_place_type<Impl<86,1376>>, M, efC};
                break;
            case 96:
                if (dim == 288) return AnyImpl{std::in_place_type<Impl<96,288>>, M, efC};
                if (dim == 384) return AnyImpl{std::in_place_type<Impl<96,384>>, M, efC};
                if (dim == 768) return AnyImpl{std::in_place_type<Impl<96,768>>, M, efC};
                break;
            case 98:
                if (dim == 784) return AnyImpl{std::in_place_type<Impl<98,784>>, M, efC};
                break;
            case 105:
                if (dim == 420) return AnyImpl{std::in_place_type<Impl<105,420>>, M, efC};
                break;
            case 113:
                if (dim == 339) return AnyImpl{std::in_place_type<Impl<113,339>>, M, efC};
                break;
            case 120:
                if (dim == 960) return AnyImpl{std::in_place_type<Impl<120,960>>, M, efC};
                break;
            case 125:
                if (dim == 500) return AnyImpl{std::in_place_type<Impl<125,500>>, M, efC};
                break;
            case 128:
                if (dim == 512) return AnyImpl{std::in_place_type<Impl<128,512>>, M, efC};
                if (dim == 1024) return AnyImpl{std::in_place_type<Impl<128,1024>>, M, efC};
                if (dim == 2048) return AnyImpl{std::in_place_type<Impl<128,2048>>, M, efC};
                break;
            case 144:
                if (dim == 432) return AnyImpl{std::in_place_type<Impl<144,432>>, M, efC};
                break;
            case 158:
                if (dim == 474) return AnyImpl{std::in_place_type<Impl<158,474>>, M, efC};
                break;
            case 171:
                if (dim == 1539) return AnyImpl{std::in_place_type<Impl<171,1539>>, M, efC};
                break;
            case 188:
                if (dim == 564) return AnyImpl{std::in_place_type<Impl<188,564>>, M, efC};
                break;
            case 192:
                if (dim == 576) return AnyImpl{std::in_place_type<Impl<192,576>>, M, efC};
                if (dim == 768) return AnyImpl{std::in_place_type<Impl<192,768>>, M, efC};
                break;
            case 196:
                if (dim == 784) return AnyImpl{std::in_place_type<Impl<196,784>>, M, efC};
                break;
            case 240:
                if (dim == 960) return AnyImpl{std::in_place_type<Impl<240,960>>, M, efC};
                break;
            case 256:
                if (dim == 1024) return AnyImpl{std::in_place_type<Impl<256,1024>>, M, efC};
                if (dim == 2048) return AnyImpl{std::in_place_type<Impl<256,2048>>, M, efC};
                if (dim == 4096) return AnyImpl{std::in_place_type<Impl<256,4096>>, M, efC};
                break;
            case 288:
                if (dim == 864) return AnyImpl{std::in_place_type<Impl<288,864>>, M, efC};
                break;
            case 294:
                if (dim == 882) return AnyImpl{std::in_place_type<Impl<294,882>>, M, efC};
                break;
            case 342:
                if (dim == 1710) return AnyImpl{std::in_place_type<Impl<342,1710>>, M, efC};
                break;
            case 360:
                if (dim == 1080) return AnyImpl{std::in_place_type<Impl<360,1080>>, M, efC};
                break;
            case 384:
                if (dim == 1152) return AnyImpl{std::in_place_type<Impl<384,1152>>, M, efC};
                break;
            case 512:
                if (dim == 1024) return AnyImpl{std::in_place_type<Impl<512,1024>>, M, efC};
                if (dim == 2048) return AnyImpl{std::in_place_type<Impl<512,2048>>, M, efC};
                if (dim == 4096) return AnyImpl{std::in_place_type<Impl<512,4096>>, M, efC};
                break;
            case 513:
                if (dim == 1539) return AnyImpl{std::in_place_type<Impl<513,1539>>, M, efC};
                break;
            case 768:
                if (dim == 2304) return AnyImpl{std::in_place_type<Impl<768,2304>>, M, efC};
                break;
            case 1024:
                if (dim == 1024) return AnyImpl{std::in_place_type<Impl<1024,1024>>, M, efC};
                if (dim == 4096) return AnyImpl{std::in_place_type<Impl<1024,4096>>, M, efC};
                break;
            case 1536:
                if (dim == 4608) return AnyImpl{std::in_place_type<Impl<1536,4608>>, M, efC};
                break;
            default:
                break;
        }
        printf("Input (numSubspaces, dim) is (%lu,%lu)\n", numSubspaces, dim);
        throw std::invalid_argument("Unsupported (numSubspaces, dim) combination");
    }
    static AnyImpl makeImplForLoad(size_t dim, size_t numSubspaces) {
        switch (numSubspaces) {
            case 3:
                if (dim == 51) return AnyImpl{std::in_place_type<Impl<3,51>>};
                break;
            case 4:
                if (dim == 68) return AnyImpl{std::in_place_type<Impl<4,68>>};
                break;
            case 6:
                if (dim == 54) return AnyImpl{std::in_place_type<Impl<6,54>>};
                if (dim == 96) return AnyImpl{std::in_place_type<Impl<6,96>>};
                if (dim == 102) return AnyImpl{std::in_place_type<Impl<6,102>>};
                break;
            case 8:
                if (dim == 72) return AnyImpl{std::in_place_type<Impl<8,72>>};
                if (dim == 128) return AnyImpl{std::in_place_type<Impl<8,128>>};
                if (dim == 192) return AnyImpl{std::in_place_type<Impl<8,192>>};
                if (dim == 304) return AnyImpl{std::in_place_type<Impl<8,304>>};
                if (dim == 784) return AnyImpl{std::in_place_type<Impl<8,784>>};
                break;
            case 9:
                if (dim == 153) return AnyImpl{std::in_place_type<Impl<9,153>>};
                break;
            case 12:
                if (dim == 96) return AnyImpl{std::in_place_type<Impl<12,96>>};
                if (dim == 108) return AnyImpl{std::in_place_type<Impl<12,108>>};
                if (dim == 132) return AnyImpl{std::in_place_type<Impl<12,132>>};
                if (dim == 192) return AnyImpl{std::in_place_type<Impl<12,192>>};
                if (dim == 264) return AnyImpl{std::in_place_type<Impl<12,264>>};
                if (dim == 516) return AnyImpl{std::in_place_type<Impl<12,516>>};
                break;
            case 13:
                if (dim == 52) return AnyImpl{std::in_place_type<Impl<13,52>>};
                if (dim == 104) return AnyImpl{std::in_place_type<Impl<13,104>>};
                if (dim == 208) return AnyImpl{std::in_place_type<Impl<13,208>>};
                break;
            case 16:
                if (dim == 64) return AnyImpl{std::in_place_type<Impl<16,64>>};
                if (dim == 80) return AnyImpl{std::in_place_type<Impl<16,80>>};
                if (dim == 128) return AnyImpl{std::in_place_type<Impl<16,128>>};
                if (dim == 256) return AnyImpl{std::in_place_type<Impl<16,256>>};
                if (dim == 512) return AnyImpl{std::in_place_type<Impl<16,512>>};
                if (dim == 768) return AnyImpl{std::in_place_type<Impl<16,768>>};
                if (dim == 4096) return AnyImpl{std::in_place_type<Impl<16,4096>>};
                break;
            case 19:
                if (dim == 57) return AnyImpl{std::in_place_type<Impl<19,57>>};
                if (dim == 152) return AnyImpl{std::in_place_type<Impl<19,152>>};
                if (dim == 304) return AnyImpl{std::in_place_type<Impl<19,304>>};
                break;
            case 20:
                if (dim == 100) return AnyImpl{std::in_place_type<Impl<20,100>>};
                if (dim == 140) return AnyImpl{std::in_place_type<Impl<20,140>>};
                if (dim == 200) return AnyImpl{std::in_place_type<Impl<20,200>>};
                if (dim == 260) return AnyImpl{std::in_place_type<Impl<20,260>>};
                if (dim == 780) return AnyImpl{std::in_place_type<Impl<20,780>>};
                if (dim == 1040) return AnyImpl{std::in_place_type<Impl<20,1040>>};
                break;
            case 24:
                if (dim == 72) return AnyImpl{std::in_place_type<Impl<24,72>>};
                if (dim == 96) return AnyImpl{std::in_place_type<Impl<24,96>>};
                if (dim == 120) return AnyImpl{std::in_place_type<Impl<24,120>>};
                if (dim == 168) return AnyImpl{std::in_place_type<Impl<24,168>>};
                if (dim == 192) return AnyImpl{std::in_place_type<Impl<24,192>>};
                if (dim == 264) return AnyImpl{std::in_place_type<Impl<24,264>>};
                if (dim == 384) return AnyImpl{std::in_place_type<Impl<24,384>>};
                if (dim == 432) return AnyImpl{std::in_place_type<Impl<24,432>>};
                if (dim == 2064) return AnyImpl{std::in_place_type<Impl<24,2064>>};
                break;
            case 25:
                if (dim == 100) return AnyImpl{std::in_place_type<Impl<25,100>>};
                if (dim == 200) return AnyImpl{std::in_place_type<Impl<25,200>>};
                break;
            case 26:
                if (dim == 442) return AnyImpl{std::in_place_type<Impl<26,442>>};
                break;
            case 28:
                if (dim == 280) return AnyImpl{std::in_place_type<Impl<28,280>>};
                if (dim == 392) return AnyImpl{std::in_place_type<Impl<28,392>>};
                if (dim == 784) return AnyImpl{std::in_place_type<Impl<28,784>>};
                if (dim == 1372) return AnyImpl{std::in_place_type<Impl<28,1372>>};
                break;
            case 31:
                if (dim == 527) return AnyImpl{std::in_place_type<Impl<31,527>>};
                break;
            case 32:
                if (dim == 96) return AnyImpl{std::in_place_type<Impl<32,96>>};
                if (dim == 128) return AnyImpl{std::in_place_type<Impl<32,128>>};
                if (dim == 256) return AnyImpl{std::in_place_type<Impl<32,256>>};
                if (dim == 512) return AnyImpl{std::in_place_type<Impl<32,512>>};
                break;
            case 36:
                if (dim == 108) return AnyImpl{std::in_place_type<Impl<36,108>>};
                if (dim == 288) return AnyImpl{std::in_place_type<Impl<36,288>>};
                if (dim == 396) return AnyImpl{std::in_place_type<Impl<36,396>>};
                break;
            case 38:
                if (dim == 114) return AnyImpl{std::in_place_type<Impl<38,114>>};
                if (dim == 152) return AnyImpl{std::in_place_type<Impl<38,152>>};
                if (dim == 304) return AnyImpl{std::in_place_type<Impl<38,304>>};
                break;
            case 40:
                if (dim == 160) return AnyImpl{std::in_place_type<Impl<40,160>>};
                if (dim == 320) return AnyImpl{std::in_place_type<Impl<40,320>>};
                break;
            case 48:
                if (dim == 144) return AnyImpl{std::in_place_type<Impl<48,144>>};
                if (dim == 192) return AnyImpl{std::in_place_type<Impl<48,192>>};
                if (dim == 384) return AnyImpl{std::in_place_type<Impl<48,384>>};
                if (dim == 768) return AnyImpl{std::in_place_type<Impl<48,768>>};
                if (dim == 960) return AnyImpl{std::in_place_type<Impl<48,960>>};
                break;
            case 49:
                if (dim == 784) return AnyImpl{std::in_place_type<Impl<49,784>>};
                break;
            case 50:
                if (dim == 200) return AnyImpl{std::in_place_type<Impl<50,200>>};
                break;
            case 52:
                if (dim == 104) return AnyImpl{std::in_place_type<Impl<52,104>>};
                if (dim == 260) return AnyImpl{std::in_place_type<Impl<52,260>>};
                break;
            case 53:
                if (dim == 424) return AnyImpl{std::in_place_type<Impl<53,424>>};
                break;
            case 56:
                if (dim == 168) return AnyImpl{std::in_place_type<Impl<56,168>>};
                if (dim == 280) return AnyImpl{std::in_place_type<Impl<56,280>>};
                break;
            case 60:
                if (dim == 180) return AnyImpl{std::in_place_type<Impl<60,180>>};
                if (dim == 960) return AnyImpl{std::in_place_type<Impl<60,960>>};
                break;
            case 63:
                if (dim == 504) return AnyImpl{std::in_place_type<Impl<63,504>>};
                break;
            case 64:
                if (dim == 256) return AnyImpl{std::in_place_type<Impl<64,256>>};
                if (dim == 320) return AnyImpl{std::in_place_type<Impl<64,320>>};
                if (dim == 512) return AnyImpl{std::in_place_type<Impl<64,512>>};
                if (dim == 1024) return AnyImpl{std::in_place_type<Impl<64,1024>>};
                break;
            case 68:
                if (dim == 204) return AnyImpl{std::in_place_type<Impl<68,204>>};
                if (dim == 272) return AnyImpl{std::in_place_type<Impl<68,272>>};
                if (dim == 544) return AnyImpl{std::in_place_type<Impl<68,544>>};
                break;
            case 72:
                if (dim == 216) return AnyImpl{std::in_place_type<Impl<72,216>>};
                break;
            case 75:
                if (dim == 225) return AnyImpl{std::in_place_type<Impl<75,225>>};
                if (dim == 300) return AnyImpl{std::in_place_type<Impl<75,300>>};
                break;
            case 86:
                if (dim == 1376) return AnyImpl{std::in_place_type<Impl<86,1376>>};
                break;
            case 96:
                if (dim == 288) return AnyImpl{std::in_place_type<Impl<96,288>>};
                if (dim == 384) return AnyImpl{std::in_place_type<Impl<96,384>>};
                if (dim == 768) return AnyImpl{std::in_place_type<Impl<96,768>>};
                break;
            case 98:
                if (dim == 784) return AnyImpl{std::in_place_type<Impl<98,784>>};
                break;
            case 105:
                if (dim == 420) return AnyImpl{std::in_place_type<Impl<105,420>>};
                break;
            case 113:
                if (dim == 339) return AnyImpl{std::in_place_type<Impl<113,339>>};
                break;
            case 120:
                if (dim == 960) return AnyImpl{std::in_place_type<Impl<120,960>>};
                break;
            case 125:
                if (dim == 500) return AnyImpl{std::in_place_type<Impl<125,500>>};
                break;
            case 128:
                if (dim == 512) return AnyImpl{std::in_place_type<Impl<128,512>>};
                if (dim == 1024) return AnyImpl{std::in_place_type<Impl<128,1024>>};
                if (dim == 2048) return AnyImpl{std::in_place_type<Impl<128,2048>>};
                break;
            case 144:
                if (dim == 432) return AnyImpl{std::in_place_type<Impl<144,432>>};
                break;
            case 158:
                if (dim == 474) return AnyImpl{std::in_place_type<Impl<158,474>>};
                break;
            case 171:
                if (dim == 1539) return AnyImpl{std::in_place_type<Impl<171,1539>>};
                break;
            case 188:
                if (dim == 564) return AnyImpl{std::in_place_type<Impl<188,564>>};
                break;
            case 192:
                if (dim == 576) return AnyImpl{std::in_place_type<Impl<192,576>>};
                if (dim == 768) return AnyImpl{std::in_place_type<Impl<192,768>>};
                break;
            case 196:
                if (dim == 784) return AnyImpl{std::in_place_type<Impl<196,784>>};
                break;
            case 240:
                if (dim == 960) return AnyImpl{std::in_place_type<Impl<240,960>>};
                break;
            case 256:
                if (dim == 1024) return AnyImpl{std::in_place_type<Impl<256,1024>>};
                if (dim == 2048) return AnyImpl{std::in_place_type<Impl<256,2048>>};
                if (dim == 4096) return AnyImpl{std::in_place_type<Impl<256,4096>>};
                break;
            case 288:
                if (dim == 864) return AnyImpl{std::in_place_type<Impl<288,864>>};
                break;
            case 294:
                if (dim == 882) return AnyImpl{std::in_place_type<Impl<294,882>>};
                break;
            case 342:
                if (dim == 1710) return AnyImpl{std::in_place_type<Impl<342,1710>>};
                break;
            case 360:
                if (dim == 1080) return AnyImpl{std::in_place_type<Impl<360,1080>>};
                break;
            case 384:
                if (dim == 1152) return AnyImpl{std::in_place_type<Impl<384,1152>>};
                break;
            case 512:
                if (dim == 1024) return AnyImpl{std::in_place_type<Impl<512,1024>>};
                if (dim == 2048) return AnyImpl{std::in_place_type<Impl<512,2048>>};
                if (dim == 4096) return AnyImpl{std::in_place_type<Impl<512,4096>>};
                break;
            case 513:
                if (dim == 1539) return AnyImpl{std::in_place_type<Impl<513,1539>>};
                break;
            case 768:
                if (dim == 2304) return AnyImpl{std::in_place_type<Impl<768,2304>>};
                break;
            case 1024:
                if (dim == 1024) return AnyImpl{std::in_place_type<Impl<1024,1024>>};
                if (dim == 4096) return AnyImpl{std::in_place_type<Impl<1024,4096>>};
                break;
            case 1536:
                if (dim == 4608) return AnyImpl{std::in_place_type<Impl<1536,4608>>};
                break;
            default:
                break;
        }
        printf("Input (numSubspaces, dim) is (%lu,%lu)\n", numSubspaces, dim);
        throw std::invalid_argument("Unsupported (numSubspaces, dim) combination");
    }


public:
    MNGGIndex(size_t M, size_t efConstruction, size_t numSubspaces, size_t dim)
        : impl(makeImpl(dim, numSubspaces, M, efConstruction)) {}

    MNGGIndex(py::object filepath, size_t numSubspaces, size_t dim)
        : impl(makeImplForLoad(dim, numSubspaces))
    {
        const auto path = canon_path(filepath);
        std::visit([&](auto& x){ x.load(path); }, impl);
    }

    MNGGIndex(py::object filepath, py::object rawVectors, size_t numSubspaces, size_t dim)
        : impl(makeImplForLoad(dim, numSubspaces))
    {
        const auto path = canon_path(filepath);
        std::visit([&](auto& x){ x.load(path); }, impl);

        if (rawVectors.is_none()) {
            std::visit([&](auto& x){ x.setRawVectors(nullptr); }, impl);
        } else {
            //auto rv = py::array_t<dist_t, py::array::c_style | py::array::forcecast>(rawVectors);

            py::array_t<dist_t> rv(rawVectors);
            if (!(rv.flags() & py::array::c_style)) {
                throw std::runtime_error("Input must be C-contiguous");
            }
            auto buf = rv.request();
            if (buf.format != py::format_descriptor<dist_t>::format()) {
                throw std::runtime_error("Wrong dtype");
            }
            dist_t* ptr = static_cast<dist_t*>(buf.ptr);

            // std::visit([&](auto& x){ x.setRawVectors(rv.data()); }, impl);
            std::visit([&](auto& x){ x.setRawVectors(ptr); }, impl);
        }
    }


    void save(py::object filepath) {
        const auto path = canon_path(filepath);
        std::visit([&](auto& x){ x.save(path); }, impl);
    }

    void load(py::object filepath) {
        const auto path = canon_path(filepath);
        std::visit([&](auto& x){ x.load(path); }, impl);
    }

    void load(py::object filepath, py::object rawVectors) {
        load(filepath);
        if (rawVectors.is_none()) {
            std::visit([&](auto& x){ x.setRawVectors(nullptr); }, impl);
        } else {
            auto rv = py::array_t<dist_t, py::array::c_style | py::array::forcecast>(rawVectors);
            std::visit([&](auto& x){ x.setRawVectors(rv.data()); }, impl);
        }
    }

    size_t addPoints(py::object pqCentroids, py::object pqCodes, size_t numVectors,
                   py::object rawVectors, py::object toExternalID)
    {
        return std::visit([&](auto& x){ return x.addPoints(pqCentroids, pqCodes, numVectors, rawVectors, toExternalID); }, impl);
    }

    py::object searchKNNPQ(py::object rot, py::array oQueries, size_t efSearch, size_t k, size_t numRefine) {
        return std::visit([&](auto& x){ return x.searchKNNPQ(rot, oQueries, efSearch, k, numRefine); }, impl);
    }

    py::object searchKNNPQ16(py::object queries, py::array oQueries, size_t efSearch, size_t k, size_t numRefine) {
        return std::visit([&](auto& x){ return x.searchKNNPQ16(queries, oQueries, efSearch, k, numRefine); }, impl);
    }


    py::object searchKNN(py::array oQueries, size_t efSearch, size_t k) {
        return std::visit([&](auto& x){ return x.searchKNN(oQueries, efSearch, k); }, impl);
    }
};


