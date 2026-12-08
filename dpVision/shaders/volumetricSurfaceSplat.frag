#version 330 core
in vec3 vColor;
in float vValid;
out vec4 fragColor;
void main() {
    if (vValid < 0.5) discard;
    vec2 p = gl_PointCoord * 2.0 - 1.0;
    if (dot(p, p) > 1.0) discard;
    fragColor = vec4(vColor, 1.0);
}
