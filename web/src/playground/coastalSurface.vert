attribute vec3 vertex_position;
attribute vec2 vertex_texCoord0;
attribute vec2 vertex_texCoord1;
attribute vec2 vertex_texCoord2;
uniform mat4 matrix_model;
uniform mat4 matrix_viewProjection;
varying vec2 coast;
varying vec2 flow;
varying vec2 aeration;
varying vec3 worldPosition;
void main() {
    coast = vertex_texCoord0;
    flow = vertex_texCoord1;
    aeration = vertex_texCoord2;
    vec4 p = matrix_model * vec4(vertex_position, 1.0);
    worldPosition = p.xyz;
    gl_Position = matrix_viewProjection * p;
}
