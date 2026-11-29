uniform sampler2D uLandmarkColor;
uniform vec2 uFillOffset;
uniform vec3 uLandmarkBackground;
varying vec2 vUv0;

void main(void) {
    vec4 center = texture2D(uLandmarkColor, vUv0);
    if (center.a < 0.96 && all(greaterThan(vUv0, uFillOffset)) &&
            all(lessThan(vUv0, vec2(1.0) - uFillOffset))) {
        vec2 dx = vec2(uFillOffset.x, 0.0);
        vec2 dy = vec2(0.0, uFillOffset.y);
        vec4 left = texture2D(uLandmarkColor, vUv0 - dx);
        vec4 right = texture2D(uLandmarkColor, vUv0 + dx);
        vec4 below = texture2D(uLandmarkColor, vUv0 - dy);
        vec4 above = texture2D(uLandmarkColor, vUv0 + dy);
        // Require coverage on all sides, so the pass does not extend the silhouette.
        float surrounding = min(min(left.a, right.a), min(below.a, above.a));
        if (surrounding > 0.56) {
            vec4 sum = left + right + below + above;
            vec3 nearbyColor = sum.rgb / sum.a;
            float addedCoverage = max(0.0, surrounding - center.a) * smoothstep(0.56, 0.88, surrounding);
            center += vec4(nearbyColor, 1.0) * addedCoverage;
        }
    }
    gl_FragColor = vec4(center.rgb + uLandmarkBackground * (1.0 - center.a), 1.0);
}
