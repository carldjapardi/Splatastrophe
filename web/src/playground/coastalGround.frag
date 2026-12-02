precision highp float;
varying vec2 coast;
varying vec2 groundShading;
varying vec3 worldPosition;
uniform vec3 coastalDomain;
uniform vec3 groundBackground;

float hash(vec2 p) {
    vec3 q = fract(p.xyx * vec3(.1031, .11369, .13787));
    q += dot(q, q.yzx + 19.19);
    return fract((q.x + q.y) * q.z);
}
float noise2(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3. - 2. * f);
    return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
               mix(hash(i + vec2(0, 1)), hash(i + 1.), f.x), f.y);
}
void main() {
    float broad = noise2(coast * .055);
    float pixelWidth = length(fwidth(coast));
    float fine = mix(.5, noise2(coast * 2.7), 1. - smoothstep(.08, .65, pixelWidth));
    float sediment = noise2(coast * vec2(.19, .43));
    float inland = smoothstep(12., 75., coast.y - coastalDomain.z + 8. * (broad - .5));
    vec3 sand = mix(vec3(.49, .43, .33), vec3(.65, .58, .45), broad);
    vec3 land = mix(vec3(.29, .30, .27), vec3(.39, .38, .32), sediment);
    vec3 color = mix(sand, land, inland);
    color *= .91 + .12 * sediment + .08 * fine;
    float wet = clamp(groundShading.x, 0., 1.);
    color = mix(color, color * vec3(.51, .56, .57), wet);
    float submerged = 1. - smoothstep(-2.6, .1, groundShading.y);
    color = mix(color, color * vec3(.67, .79, .79), submerged * .45);
    vec3 normal = normalize(cross(dFdx(worldPosition), dFdy(worldPosition)));
    if (normal.z < 0.) normal = -normal;
    float light = .75 + .25 * max(0., dot(normal, normalize(vec3(-.52, -.34, .78))));
    float side = 1. - smoothstep(.64, 1., abs(coast.x) / coastalDomain.x);
    float ends = smoothstep(0., 55., coast.y) * (1. - smoothstep(coastalDomain.y - 60., coastalDomain.y, coast.y));
    float edge = side * ends;
    if (edge < .001) discard;
    gl_FragColor = vec4(mix(groundBackground, color * light, edge), 1.);
}
