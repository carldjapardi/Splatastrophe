precision highp float;
varying vec2 coast;
varying vec2 flow;
varying vec2 aeration;
varying vec3 worldPosition;
uniform vec3 view_position;
uniform float waterTime;
uniform float halfCoastWidth;
uniform vec2 footprint;
uniform float shoreline;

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
vec2 rippleSlope(vec2 p, vec2 direction, float wavelength, float speed, float strength, float pixelWidth) {
    float waveNumber = 6.2831853 / wavelength;
    float phase = waveNumber * (dot(p,direction) - speed*waterTime);
    return direction * (strength * cos(phase)) * (1.-smoothstep(.45,1.25,pixelWidth/wavelength));
}
void main() {
    float h = max(flow.x,0.);
    float pixelWidth = length(fwidth(coast));
    float offset = noise2(vec2(coast.x*.16,coast.y*.07));
    vec2 p = coast + vec2(offset,-offset)*1.25;
    vec3 surfaceNormal = normalize(cross(dFdx(worldPosition),dFdy(worldPosition)));
    if (surfaceNormal.z < 0.) surfaceNormal = -surfaceNormal;
    float shallows = smoothstep(.022,.38,h);
    float wet = smoothstep(.014,.16,h + .035*(offset-.5));
    float bank = 1.-smoothstep(.48,1.,abs(coast.x)/halfCoastWidth);
    float offshore = smoothstep(0.,64.,coast.y);
    float opacity = wet*bank*offshore;
    if (opacity < .005) discard;

    vec2 slope = rippleSlope(p,vec2(.37,.929),7.3,2.5,.14,pixelWidth)
        + rippleSlope(p,vec2(-.72,.694),4.2,1.7,.12,pixelWidth)
        + rippleSlope(p,vec2(.89,.456),2.1,1.2,.10,pixelWidth)
        + rippleSlope(p,vec2(-.19,.982),1.13,1.1,.085,pixelWidth)
        + rippleSlope(p,vec2(.68,-.733),.48,.74,.06,pixelWidth);
    vec3 normal = normalize(surfaceNormal + vec3(-slope*shallows,0.));
    vec3 eye = normalize(view_position-worldPosition);
    vec3 reflectedEye = reflect(-eye,normal);
    float fresnel = .0204+.9796*pow(1.-clamp(abs(dot(normal,eye)),0.,1.),5.);
    float skyHeight = max(0.,reflectedEye.z);
    vec3 sky = mix(vec3(.37,.43,.45),vec3(.23,.38,.49),sqrt(skyHeight));
    vec3 sunRay = normalize(vec3(-.52,-.34,.78));
    float glint = max(0.,dot(normal,normalize(eye+sunRay)));
    float sun = pow(glint,mix(90.,32.,smoothstep(.22,.85,pixelWidth)));
    float transmission = exp(-h * .7 / max(.32,abs(dot(eye,normal))));
    vec3 bottom = mix(vec3(.36,.31,.22),vec3(.46,.40,.30),noise2(p*.34));
    vec3 deep = mix(vec3(.064,.23,.235),vec3(.148,.33,.30),aeration.y*.55);
    vec3 water = mix(mix(deep,bottom,transmission),sky,fresnel) + vec3(.72,.70,.53)*sun*.38;

    // Advect the foam texture with two cross-faded phases. Its coverage also travels with the solver flow.
    float phase = fract(waterTime*.20);
    float other = fract(phase+.5);
    vec2 velocity = vec2(.17*sin(coast.y*.13),clamp(flow.y,-7.,7.));
    vec2 a = p - 5.*phase*velocity;
    vec2 b = p - 5.*other*velocity;
    vec2 stretch = vec2(1.05,.43);
    float grain = mix(noise2(a*stretch),noise2(b*stretch),abs(phase*2.-1.));
    float filament = 1.-abs(2.*noise2((p+vec2(grain,0.))*vec2(.83,.26))-1.);
    float textureDetail = 1.-smoothstep(.2,1.4,pixelWidth);
    float lace = mix(.7,smoothstep(.58,.94,grain*.58+filament*.64),textureDetail);
    vec2 edge = abs(vec2(coast.x,coast.y-shoreline))-footprint;
    float distanceToWall = length(max(edge,0.))+min(max(edge.x,edge.y),0.);
    float splash = exp(-abs(distanceToWall)*1.05)*smoothstep(.9,3.,abs(flow.y));
    float crest = aeration.y * (1.-smoothstep(.15,1.25,h));
    float foam = clamp((aeration.x*.75 + crest*.77 + splash*.55)*lace,0.,1.);
    water = mix(water,vec3(.83,.87,.82),foam);
    gl_FragColor = vec4(water,opacity*clamp(.34+.59*shallows+.14*foam,0.,.98));
}
