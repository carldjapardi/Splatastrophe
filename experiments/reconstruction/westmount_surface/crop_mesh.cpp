#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Vertex = std::array<float, 6>;

bool in_building(const Vertex& v) {
    return v[0] >= -3.70f && v[0] <= 1.50f
        && v[1] >= 1.25f && v[1] <= 9.10f
        && v[2] >= 0.018f && v[2] <= 3.05f;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::vector<Vertex> vertices;
    std::string line;
    std::size_t faces = 0, selected = 0;
    while (std::getline(std::cin, line)) {
        if (line.starts_with("v ")) {
            float x, y, z, r, g, b;
            if (std::sscanf(line.c_str(), "v %f %f %f %f %f %f", &x, &y, &z, &r, &g, &b) != 6)
                throw std::runtime_error("Vertex lacks position or color");
            vertices.push_back({
                0.9999892399f*x + 0.0031117474f*y + 0.003440525f*z,
                0.7416546563f*y - 0.6707819100f*z,
                -0.0046389852f*(x - 0.0206596574f)
                  + 0.6707746923f*(y + 2.9872859367f) + 0.7416466760f*(z + 3.3029133487f),
                r, g, b,
            });
        } else if (line.starts_with("f ")) {
            const char* field = line.c_str() + 2;
            std::vector<std::size_t> indices;
            while (*field) {
                while (*field && std::isspace(static_cast<unsigned char>(*field))) ++field;
                if (!*field) break;
                char* parsed_end;
                const long obj_index = std::strtol(field, &parsed_end, 10);
                if (parsed_end == field || obj_index == 0)
                    throw std::runtime_error("Invalid face position index");
                const long index = obj_index > 0 ? obj_index - 1 : long(vertices.size()) + obj_index;
                if (index < 0 || std::size_t(index) >= vertices.size())
                    throw std::runtime_error("Face position index outside mesh");
                indices.push_back(std::size_t(index));
                while (*field && !std::isspace(static_cast<unsigned char>(*field))) ++field;
            }
            for (std::size_t i = 2; i < indices.size(); ++i) {
                ++faces;
                const auto& a = vertices[indices[0]];
                const auto& b = vertices[indices[i - 1]];
                const auto& c = vertices[indices[i]];
                if (!in_building(a) || !in_building(b) || !in_building(c)) continue;
                for (const auto* v : {&a, &b, &c})
                    std::cout.write(reinterpret_cast<const char*>(v->data()), sizeof(float)*v->size());
                ++selected;
            }
        }
    }
    std::cerr << "Vertices " << vertices.size() << ", triangles " << faces
              << ", within crop " << selected << '\n';
    return selected && std::cout.good() ? 0 : 1;
}
