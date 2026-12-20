#include <array>
#include <cstdio>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

int main() {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1 ||
        _setmode(_fileno(stdout), _O_BINARY) == -1) return 1;
#endif
    std::array<char, 64> buffer;
    while (auto n = std::fread(buffer.data(), 1, buffer.size(), stdin))
        if (std::fwrite(buffer.data(), 1, n, stdout) != n) return 1;
    return std::ferror(stdin) || std::fflush(stdout);
}
