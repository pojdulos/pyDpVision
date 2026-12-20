#version 330 core
layout(location = 0) in uint aIndex;
layout(location = 1) in vec2 aNormal;
uniform mat4 modelviewMatrix;
uniform mat4 projectionMatrix;
uniform uvec3 gridSize;
uniform vec3 origin;
uniform vec3 spacing;
uniform mat3 basis;
uniform float pointScale;
uniform vec2 viewportSize;
uniform vec3 color;
uniform int lightingEnabled;
uniform mat3 normalMatrix;
out vec3 vColor;
vec3 decodeNormal(vec2 encoded) {
    vec3 n = vec3(encoded, 1.0 - abs(encoded.x) - abs(encoded.y));
    if (n.z < 0.0) {
        vec2 signNotZero = mix(vec2(-1.0), vec2(1.0), greaterThanEqual(n.xy, vec2(0.0)));
        n.xy = (1.0 - abs(n.yx)) * signNotZero;
    }
    return normalize(n);
}
float surfaceLighting(vec3 eyeNormal) {
    vec3 normal = normalize(eyeNormal);
    vec3 lightDir = normalize(vec3(0.35, 0.5, 1.0));
    float diffuse = max(dot(normal, lightDir), 0.0);
    return 0.22 + 0.78 * diffuse;
}
void main() {
    uint x = aIndex % gridSize.x;
    uint y = (aIndex / gridSize.x) % gridSize.y;
    uint z = aIndex / (gridSize.x * gridSize.y);
    vec3 localPosition = origin + basis * (spacing * vec3(x, y, z));
    vec4 eyePosition = modelviewMatrix * vec4(localPosition, 1.0);
    vec4 clipPosition = projectionMatrix * eyePosition;
    gl_Position = clipPosition;
    vec3 pixelSize = vec3(1.0);
    for (int axis = 0; axis < 3; ++axis) {
        vec3 direction = basis[axis] * spacing[axis];
        vec4 adjacent = projectionMatrix * (eyePosition + modelviewMatrix * vec4(direction, 0.0));
        vec2 delta = (adjacent.xy / max(abs(adjacent.w), 1.0e-20)
            - clipPosition.xy / max(abs(clipPosition.w), 1.0e-20)) * viewportSize * 0.5;
        pixelSize[axis] = length(delta);
    }
    gl_PointSize = clamp(max(max(pixelSize.x, pixelSize.y), pixelSize.z) * pointScale, 1.0, 64.0);
    float lighting = lightingEnabled != 0
        ? surfaceLighting(normalMatrix * decodeNormal(aNormal)) : 1.0;
    vColor = color * lighting;
}
