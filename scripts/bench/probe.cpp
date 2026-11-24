#include <faiss/IndexHNSW.h>
#include <faiss/index_io.h>
#include <omp.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

static std::vector<char> read_all(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::cerr << "cannot open " << path << std::endl;
        std::exit(1);
    }

    std::vector<char> buf(f.tellg());
    f.seekg(0);
    f.read(buf.data(), buf.size());
    return buf;
}

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr
            << "usage: probe <hnsw.index> <queries.fvecs> <qrange.bin> "
            << "<attr.bin> <L> <ef> <out.csv>\n";
        return 1;
    }

    omp_set_num_threads(1);

    const int L = std::atoi(argv[5]);
    const int ef = std::atoi(argv[6]);

    std::unique_ptr<faiss::Index> base(
        faiss::read_index(argv[1])
    );

    auto* index =
        dynamic_cast<faiss::IndexHNSW*>(
            base.get()
        );

    if (!index) {
        std::cerr
            << "not an HNSW index: "
            << argv[1]
            << std::endl;
        return 1;
    }

    index->hnsw.efSearch = ef;

    std::vector<char> qraw =
        read_all(argv[2]);

    const int d =
        *reinterpret_cast<int*>(
            qraw.data()
        );

    const size_t row_bytes =
        4 * (size_t)(d + 1);

    const size_t nq =
        qraw.size() / row_bytes;

    std::vector<float> xq(
        nq * d
    );

    for (size_t i = 0; i < nq; i++) {
        std::memcpy(
            &xq[i * d],
            qraw.data()
                + i * row_bytes
                + 4,
            4 * d
        );
    }

    std::vector<char> rraw =
        read_all(argv[3]);

    const int* rg =
        reinterpret_cast<int*>(
            rraw.data()
        );

    if (rraw.size() != nq * 8) {
        std::cerr
            << "qrange.bin has wrong size"
            << std::endl;
        return 1;
    }

    std::vector<char> araw =
        read_all(argv[4]);

    const int* attr =
        reinterpret_cast<int*>(
            araw.data()
        );

    const size_t N =
        araw.size() / 4;

    if ((size_t)index->ntotal != N) {
        std::cerr
            << "attr size != index size"
            << std::endl;
        return 1;
    }

    std::vector<float> D(L);
    std::vector<faiss::idx_t> I(L);

    std::ofstream out(argv[7]);

    out
        << "query_index,probe_us,"
        << "probe_pass,probe_L\n";

    for (size_t i = 0; i < nq; i++) {
        auto t0 =
            std::chrono::steady_clock::now();

        index->search(
            1,
            &xq[i * d],
            L,
            D.data(),
            I.data()
        );

        int pass = 0;

        for (int j = 0; j < L; j++) {
            faiss::idx_t id = I[j];

            if (
                id >= 0
                && attr[id] >= rg[2 * i]
                && attr[id] <= rg[2 * i + 1]
            ) {
                pass++;
            }
        }

        auto t1 =
            std::chrono::steady_clock::now();

        double us =
            std::chrono::duration<
                double,
                std::micro
            >(
                t1 - t0
            ).count();

        out
            << i << ","
            << us << ","
            << pass << ","
            << L << "\n";
    }

    std::cout
        << "probe: "
        << nq
        << " queries, L="
        << L
        << ", efSearch="
        << ef
        << " -> "
        << argv[7]
        << std::endl;

    return 0;
}
