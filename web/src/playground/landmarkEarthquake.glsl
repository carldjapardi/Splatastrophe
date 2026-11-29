uniform vec4 uQuakeBaseHeight;
uniform vec3 uQuakeCell;
uniform vec2 uQuakeHalfSpan;
uniform float uQuakeShowTension;
uniform float uQuakeTime;
uniform vec4 uQuakeFrame; // base displacement xy and roof drift xy in proxy heights
uniform vec3 uQuakeGrid;
uniform float uQuakeStrainLimit;
uniform sampler2D uQuakeBreaks;

vec4 quakeRotation;
float quakeDust;
float quakeTension;

float quakeHash(vec3 cell, vec3 seed) {
    return fract(sin(dot(cell, seed)) * 43758.5453);
}

vec3 quakeTurn(vec4 rotation, vec3 offset) {
    vec3 t = 2.0 * cross(rotation.xyz, offset);
    return offset + rotation.w * t + cross(rotation.xyz, t);
}

vec3 quakeCell(vec3 local, float height) {
    vec3 uv = vec3(0.5 + 0.5*local.xy/uQuakeHalfSpan, local.z/height);
    return clamp(floor(uv*uQuakeGrid), vec3(0.0), uQuakeGrid-1.0);
}

float quakeRelease(vec3 cell) {
    vec2 sampleUV = (vec2(cell.x + cell.y*uQuakeGrid.x, cell.z) + 0.5) /
        vec2(uQuakeGrid.x*uQuakeGrid.y, uQuakeGrid.z);
    vec2 bytes = floor(textureLod(uQuakeBreaks, sampleUV, 0.0).rg * 255.0 + 0.5);
    return dot(bytes, vec2(1.0,256.0)) * 0.001;
}

float quakeRelativeTension(vec3 local, float release, float height) {
    float z = clamp(local.z/height, 0.0, 1.0);
    vec2 fiber = clamp(local.xy/uQuakeHalfSpan, -1.0, 1.0);
    float tensileStrain = max(0.0, -1.5*(1.0-z)*dot(fiber, uQuakeFrame.zw));
    return uQuakeTime <= release ? clamp(tensileStrain/uQuakeStrainLimit, 0.0, 1.0) : 0.0;
}

void modifySplatCenter(inout vec3 center) {
    quakeRotation = vec4(0.0, 0.0, 0.0, 1.0);
    quakeDust = 0.0;
    quakeTension = 0.0;
    vec3 local = center - uQuakeBaseHeight.xyz;
    float height = uQuakeBaseHeight.w;
    // A common ground motion ramps in before fragments begin to separate.
    vec2 shake = uQuakeFrame.xy * height;
    center.xy += shake;

    float foundation = 0.045 * height;
    if (local.z <= foundation) return;

    vec3 cell = quakeCell(local, height);
    vec3 pivot = (cell + 0.5) * uQuakeCell - vec3(uQuakeHalfSpan, 0.0);

    float delay = quakeHash(cell, vec3(18.1, 9.2, 57.4));
    float drift = quakeHash(cell, vec3(12.9, 78.2, 37.7));
    float roll = quakeHash(cell, vec3(61.7, 15.6, 11.9));
    float elevation = clamp(pivot.z / height, 0.0, 1.0);
    float release = quakeRelease(cell);
    if (uQuakeShowTension > 0.5) {
        quakeTension = quakeRelativeTension(local, release, height);
    }
    float fallTime = max(0.0, uQuakeTime - release);
    if (fallTime == 0.0) {
        // The upper structure sways more than the foundation before release.
        float z = clamp(local.z / height, 0.0, 1.0);
        center.xy += height * uQuakeFrame.zw * (0.5*z*z*(3.0-z));
        return;
    }

    float drop = max(0.02 * height, pivot.z - height * (0.10 + 0.12 * elevation + 0.08 * delay));
    float gravity = 1.65 * height;
    float impactTime = sqrt(2.0 * drop / gravity);
    float airborne = min(fallTime, impactTime);
    float groundTime = max(0.0, fallTime - impactTime);
    float slide = groundTime / (1.0 + 4.8 * groundTime);
    float bounce = sin(3.14159 * clamp(groundTime / 0.26, 0.0, 1.0));
    float lift = 0.052 * gravity * impactTime * bounce;

    vec2 direction = normalize(vec2(2.0 * drift - 1.0, (roll < 0.48 ? -1.0 : 1.0) * (0.32 + delay)));
    float speed = height * (0.09 + 0.30 * elevation) * (0.7 + 0.6 * drift);
    // Hold a permanent rotated pose and taper the ground slide to a stop.
    float turn = smoothstep(0.0, impactTime + 0.40, fallTime);
    float angle = turn * (roll * 2.4 - 1.2 + (roll < 0.5 ? -0.46 : 0.46));
    vec3 axis = normalize(vec3(-direction.y, direction.x, drift - 0.5));
    quakeRotation = vec4(axis * sin(angle * 0.5), cos(angle * 0.5));

    vec3 offset = quakeTurn(quakeRotation, local - pivot);
    // The projected fragment extents keep most rubble above the ground plane.
    float bottom = min(pivot.z, dot(
        abs(quakeTurn(vec4(-quakeRotation.xyz, quakeRotation.w), vec3(0.0, 0.0, 1.0))),
        uQuakeCell * vec3(0.53, 0.53, 0.52)
    ));
    pivot.z = max(bottom, pivot.z - 0.5 * gravity * airborne * airborne + lift);
    center = uQuakeBaseHeight.xyz + pivot + offset;
    center.xy += shake + direction * speed * (airborne + slide);
    quakeDust = 0.13 * sin(3.14159 * clamp(groundTime / 0.65, 0.0, 1.0));
}

void modifySplatRotationScale(vec3 originalCenter, vec3 modifiedCenter, inout vec4 rotation, inout vec3 scale) {
    rotation = quatMul(quakeRotation, rotation);
}

void modifySplatColor(vec3 center, inout vec4 color) {
    if (uQuakeShowTension < 0.5) {
        color.rgb = mix(color.rgb, vec3(0.50, 0.46, 0.40), quakeDust);
        return;
    }

    #ifdef GSPLAT_WORKBUFFER_GEOMETRY
        // A color-only work-buffer update skips modifySplatCenter.
        quakeTension = 0.0;
        vec3 local = (matrix_model * vec4(getCenter(), 1.0)).xyz - uQuakeBaseHeight.xyz;
        float height = uQuakeBaseHeight.w;
        float foundation = 0.045 * height;
        if (local.z > foundation) {
            float release = quakeRelease(quakeCell(local, height));
            quakeTension = quakeRelativeTension(local, release, height);
        }
    #endif

    const vec3 blue = vec3(0.18, 0.39, 0.91);
    const vec3 cyan = vec3(0.21, 0.79, 0.91);
    const vec3 gold = vec3(1.00, 0.81, 0.22);
    const vec3 red = vec3(0.95, 0.18, 0.20);
    vec3 heat = mix(blue, cyan, clamp(3.0 * quakeTension, 0.0, 1.0));
    heat = mix(heat, gold, clamp(3.0 * quakeTension - 1.0, 0.0, 1.0));
    heat = mix(heat, red, clamp(3.0 * quakeTension - 2.0, 0.0, 1.0));
    float luminance = dot(clamp(color.rgb, 0.0, 1.0), vec3(0.2126, 0.7152, 0.0722));
    color.rgb = heat * mix(0.52, 1.0, luminance);
}
