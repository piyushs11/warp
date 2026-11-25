#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <vector>

static std::vector<int> read_ints(const char* path) {
    std::ifstream f(
        path,
        std::ios::binary | std::ios::ate
    );

    if (!f) {
        std::cerr
            << "cannot open "
            << path
            << std::endl;

        std::exit(1);
    }

    std::vector<int> v(
        f.tellg() / 4
    );

    f.seekg(0);

    f.read(
        reinterpret_cast<char*>(
            v.data()
        ),
        v.size() * 4
    );

    return v;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr
            << "usage: sigma_g "
            << "<attr.bin> "
            << "<qrange.bin> "
            << "<out.csv>\n";

        return 1;
    }

    std::vector<int> a =
        read_ints(argv[1]);

    std::sort(
        a.begin(),
        a.end()
    );

    std::vector<int> rg =
        read_ints(argv[2]);

    const size_t nq =
        rg.size() / 2;

    std::ofstream out(
        argv[3]
    );

    out
        << "query_index,"
        << "sigma_g_us,"
        << "count\n";

    volatile long sink = 0;

    for (
        size_t i = 0;
        i < nq;
        i++
    ) {
        auto t0 =
            std::chrono::steady_clock::now();

        auto lo =
            std::lower_bound(
                a.begin(),
                a.end(),
                rg[2 * i]
            );

        auto hi =
            std::upper_bound(
                lo,
                a.end(),
                rg[2 * i + 1]
            );

        long count =
            hi - lo;

        auto t1 =
            std::chrono::steady_clock::now();

        sink += count;

        out
            << i
            << ","
            << std::chrono::duration<
                   double,
                   std::micro
               >(
                   t1 - t0
               ).count()
            << ","
            << count
            << "\n";
    }

    std::cout
        << "sigma_g: "
        << nq
        << " queries over N="
        << a.size()
        << " -> "
        << argv[3]
        << std::endl;

    return 0;
}
