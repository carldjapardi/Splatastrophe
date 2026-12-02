attribute vec3 vertex_position;
attribute vec2 vertex_texCoord0;
attribute vec2 vertex_texCoord1;
uniform mat4 matrix_model;
uniform mat4 matrix_viewProjection;
varying vec2 coast;
varying vec2 groundShading;
varying vec3 worldPosition;
void main() {
    coast = vertex_texCoord0;
    groundShading = vertex_texCoord1;
    vec4 p = matrix_model * vec4(vertex_position, 1.0);
    worldPosition = p.xyz;
    gl_Position = matrix_viewProjection * p;
}
