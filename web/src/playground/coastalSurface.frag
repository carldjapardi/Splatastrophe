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

    float phase = fract(waterTime*.20);
    float other = fract(phase+.5);
    float blend = abs(phase*2.-1.);
    vec2 velocity = vec2(.08*sin(coast.y*.13),clamp(flow.y,-12.,12.));
    vec2 a = p - 5.*phase*velocity;
    vec2 b = p - 5.*other*velocity;
    float roughness = mix(noise2(a*.42),noise2(b*.42),blend);
    vec2 slope = rippleSlope(p,vec2(.37,.929),7.3,1.6+.46*flow.y,.12,pixelWidth)
        + rippleSlope(p,vec2(-.72,.694),4.2,1.1+.35*flow.y,.105,pixelWidth)
        + rippleSlope(p,vec2(.89,.456),2.1,.8+.23*flow.y,.08,pixelWidth)
        + rippleSlope(p,vec2(-.19,.982),1.13,.65+.49*flow.y,.07,pixelWidth)
        + rippleSlope(p,vec2(.68,-.733),.48,.45-.37*flow.y,.045,pixelWidth);
    slope *= .7+.6*roughness;
    vec3 normal = normalize(surfaceNormal + vec3(-slope*shallows,0.));
    vec3 eye = normalize(view_position-worldPosition);
    vec3 reflectedEye = reflect(-eye,normal);
    float fresnel = .0204+.9796*pow(1.-clamp(abs(dot(normal,eye)),0.,1.),5.);
    float skyHeight = max(0.,reflectedEye.z);
    vec3 sky = mix(vec3(.26,.29,.33),vec3(.105,.16,.235),sqrt(skyHeight));
    vec3 sunRay = normalize(vec3(-.52,-.34,.78));
    float glint = max(0.,dot(normal,normalize(eye+sunRay)));
    float sun = pow(glint,mix(130.,48.,smoothstep(.22,.85,pixelWidth)));
    float transmission = exp(-h * 1.1 / max(.22,abs(dot(eye,normal))));
    vec3 bottom = mix(vec3(.20,.205,.19),vec3(.30,.285,.24),noise2(p*.34));
    vec3 deep = mix(vec3(.024,.063,.105),vec3(.075,.12,.155),aeration.y*.3);
    vec3 water = mix(mix(deep,bottom,transmission),sky,fresnel) + vec3(.64,.70,.76)*sun*.32;

    vec2 stretch = vec2(.85,.12);
    float grain = mix(noise2(a*stretch),noise2(b*stretch),blend);
    float patches = mix(noise2(a*.16),noise2(b*.16),blend);
    float textureDetail = 1.-smoothstep(.2,1.4,pixelWidth);
    float streaks = mix(.14,smoothstep(.57,.83,grain)*smoothstep(.28,.72,patches),textureDetail);
    float impactFace = coast.y-shoreline + sign(flow.y)*footprint.y;
    float splash = exp(-abs(impactFace)*1.6)
        * (1.-smoothstep(footprint.x,footprint.x+1.,abs(coast.x)))
        * smoothstep(1.5,5.,abs(flow.y))*smoothstep(.04,.3,h);
    float front = aeration.y * (1.-smoothstep(.18,1.1,h))*smoothstep(.015,.09,h);
    float coverage = pow(clamp(aeration.x,0.,1.),1.5);
    float foam = clamp(streaks*(coverage*.48+aeration.y*.3)
        + (front*.32+splash*.2)*smoothstep(.34,.7,grain),0.,.68);
    water += vec3(.025,.035,.045)*(grain-.5)*smoothstep(.3,3.,abs(flow.y));
    water = mix(water,vec3(.74,.78,.80),foam);
    gl_FragColor = vec4(water,opacity*clamp(.38+.57*shallows+.12*foam,0.,.98));
}
