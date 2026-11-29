precision highp float;
varying vec2 coast;
varying vec2 flow;
varying vec3 worldPosition;
uniform vec3 view_position;
uniform float waterTime;
uniform float halfCoastWidth;
uniform vec2 footprint;

float hash(vec2 p) {
    vec3 q = fract(p.xyx * vec3(.1031,.11369,.13787));
    q += dot(q, q.yzx + 19.19);
    return fract((q.x + q.y) * q.z);
}
float noise2(vec2 p) {
    vec2 i = floor(p), f = fract(p);
    f = f * f * (3. - 2. * f);
    return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),
               mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);
}
float ripple(vec2 p) {
    float warp = noise2(p*.12);
    return noise2(p*.58 + warp) + .36*noise2(mat2(.76,.65,-.65,.76)*p*1.62+2.*warp);
}
void main() {
    float h = max(flow.x, 0.);
    // Short, cross-faded advection windows avoid stretching a texture across an entire bore.
    vec2 p = coast;
    float phase = fract(waterTime*.28);
    float other = fract(phase+.5);
    vec2 velocity = vec2(.14*sin(coast.y*.16),clamp(flow.y,-6.,6.));
    vec2 a = p - velocity*(phase-.5)*2.6;
    vec2 b = p - velocity*(other-.5)*2.6;
    float blend = abs(phase*2.-1.);
    float grain = mix(noise2(a*1.3)+.38*noise2(a*3.2),noise2(b*1.3)+.38*noise2(b*3.2),blend);
    float wet = smoothstep(.012,.13,h+.043*(grain-.75));
    float bank = smoothstep(0.,.18,1.-abs(coast.x)/halfCoastWidth);
    float offshore = smoothstep(0.,25.,coast.y);
    float opacity = wet*bank*offshore;
    if (opacity < .01) discard;
    vec2 uv = p*2.2 + vec2(.17,-.28)*waterTime + .55*vec2(noise2(p*.26),noise2(p*.16+7.));
    float stepSize = max(.13, min(2., length(fwidth(uv))*.65));
    float detail = 1./(1.+.4*length(fwidth(uv)));
    vec2 slope = vec2(ripple(uv+vec2(stepSize,0))-ripple(uv-vec2(stepSize,0)),
                      ripple(uv+vec2(0,stepSize))-ripple(uv-vec2(0,stepSize))) / (2.*stepSize);
    vec3 surfaceNormal = normalize(cross(dFdx(worldPosition),dFdy(worldPosition)));
    if (surfaceNormal.z < 0.) surfaceNormal *= -1.;
    vec3 normal = normalize(surfaceNormal+vec3(-slope*.46*detail,0.));
    vec3 eye = normalize(view_position-worldPosition);
    float fresnel = .035+.79*pow(1.-clamp(abs(dot(normal,eye)),0.,1.),4.);
    vec3 sky = mix(vec3(.30,.40,.46),vec3(.60,.69,.72),noise2(p*.042));
    vec3 body = mix(vec3(.28,.32,.27),vec3(.055,.215,.24),smoothstep(.05,2.5,h));
    vec3 water = mix(body,sky,fresnel);
    float sun = max(0.,dot(normal,normalize(eye+normalize(vec3(-.4,-.32,.85)))));
    water += vec3(.94,.88,.72)*.42*pow(sun,62.);
    float front = (1.-smoothstep(.12,1.15,h))*smoothstep(.018,.20,h);
    float boil = clamp(length(vec2(dFdx(h),dFdy(h)))/max(length(fwidth(coast)),.001)*2.4,0.,.65);
    vec2 edge = abs(vec2(p.x,p.y-270.))-footprint;
    float distanceToWall = length(max(edge,0.))+min(max(edge.x,edge.y),0.);
    float obstacle = exp(-abs(distanceToWall)*.93)*smoothstep(.8,3.,abs(flow.y));
    float turbulence = smoothstep(.7,2.8,abs(flow.y))*(.35+.65*noise2(a*.24));
    float foam = smoothstep(.54,.92,grain+.22*noise2(a*.33))
      * clamp(front+boil+.76*turbulence+.8*obstacle,0.,1.);
    foam += .38*obstacle*smoothstep(.3,.8,grain);
    water = mix(water,vec3(.80,.84,.80),foam*.94);
    gl_FragColor = vec4(water,opacity*mix(.58,.96,smoothstep(.04,.95,h)));
}
