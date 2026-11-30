#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

struct Point { float x, y, z; };

float edge(Point a, Point b, float x, float y) {
    return (b.x-a.x)*(y-a.y)-(b.y-a.y)*(x-a.x);
}

int main(int argc, char** argv) {
    if (argc != 5) return 1;
    FILE* input = std::fopen(argv[1], "rb");
    FILE* output = std::fopen(argv[2], "wb");
    int width = std::atoi(argv[3]), height = std::atoi(argv[4]);
    if (!input || !output || width <= 0 || height <= 0) return 1;
    std::vector<float> depth(width * height, std::numeric_limits<float>::infinity());
    Point tri[3];
    while (std::fread(tri, sizeof(tri), 1, input) == 1) {
        const auto [a, b, c] = tri;
        if (std::min({a.z,b.z,c.z}) <= 0) continue;
        const float area = edge(a,b,c.x,c.y);
        if (std::abs(area) < 1e-8f) continue;
        int left = std::max(0, (int)std::floor(std::min({a.x,b.x,c.x})));
        int top = std::max(0, (int)std::floor(std::min({a.y,b.y,c.y})));
        int right = std::min(width-1, (int)std::ceil(std::max({a.x,b.x,c.x})));
        int bottom = std::min(height-1, (int)std::ceil(std::max({a.y,b.y,c.y})));
        for (int y = top; y <= bottom; ++y)
            for (int x = left; x <= right; ++x) {
                float u = edge(b,c,x+.5f,y+.5f)/area;
                float v = edge(c,a,x+.5f,y+.5f)/area;
                float w = edge(a,b,x+.5f,y+.5f)/area;
                if (u < 0 || v < 0 || w < 0) continue;
                float z = 1/(u/a.z + v/b.z + w/c.z);
                auto& saved = depth[y * width + x];
                saved = std::min(z, saved);
            }
    }
    const auto written = std::fwrite(depth.data(), sizeof(float), depth.size(), output);
    std::fclose(input);
    return std::fclose(output) || written != depth.size();
}
