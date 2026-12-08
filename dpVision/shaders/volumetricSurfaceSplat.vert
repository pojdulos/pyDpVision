#version 330 core
layout(location = 0) in uint aIndex;
layout(location = 1) in float aValue;
uniform mat4 modelviewMatrix;
uniform mat4 projectionMatrix;
uniform float minColor;
uniform float maxColor;
uniform float pointSize;
uniform int lightingEnabled;
uniform int sizeX;
uniform vec3 imagePosition;
uniform vec3 axisX;
uniform vec3 axisY;
uniform vec2 pixelSpacing;
uniform vec3 f[7];
uniform vec3 fcolors[7];
uniform int diagnosticStage;
uniform vec3 diagnosticWorld;
uniform vec3 diagnosticColor;
out vec3 vColor;
out float vValid;
vec3 filterColor(int i, float value) {
    if (f[i][2] > f[i][1]) {
        value = (value - f[i][1]) / (f[i][2] - f[i][1]);
        return fcolors[i] * vec3(value);
    }
    return fcolors[i];
}
float surfaceLighting(vec3 position) {
    vec3 viewPos = vec3(0.0, 0.0, 200.0);
    vec3 lightPos = viewPos;
    vec3 normal = vec3(0.0, 0.0, 1.0);
    vec3 lightDir = normalize(lightPos - position);
    float diffuse = max(dot(normal, lightDir), 0.0);
    vec3 viewDir = normalize(viewPos - position);
    vec3 reflectDir = reflect(-lightDir, normal);
    float specular = 0.5 * pow(max(dot(viewDir, reflectDir), 0.0), 32.0);
    return 0.6 + diffuse + specular;
}
void main() {
    if (diagnosticStage == 1) {
        gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
        gl_PointSize = 9.0;
        vColor = diagnosticColor;
        vValid = 1.0;
        return;
    }
    if (diagnosticStage == 2) {
        gl_Position = projectionMatrix * modelviewMatrix * vec4(diagnosticWorld, 1.0);
        gl_PointSize = 9.0;
        vColor = diagnosticColor;
        vValid = 1.0;
        return;
    }
    vColor = vec3(0.0);
    vValid = 0.0;
    int y = int(aIndex) / sizeX;
    int x = int(aIndex) - y * sizeX;
    vec3 position = imagePosition + axisX * (pixelSpacing.x * float(x))
        + axisY * (pixelSpacing.y * float(y));
    float lighting = lightingEnabled != 0 ? surfaceLighting(position) : 1.0;
    gl_Position = projectionMatrix * modelviewMatrix * vec4(position, 1.0);
    gl_PointSize = clamp(pointSize, 1.0, 64.0);
    if (diagnosticStage == 3) {
        vColor = diagnosticColor;
        vValid = 1.0;
        return;
    }
    for (int i = 0; i < 7; ++i) {
        if (f[i][0] != 0.0 && aValue >= f[i][1] && aValue <= f[i][2]) {
            vColor = filterColor(i, aValue) * lighting;
            vValid = 1.0;
            return;
        }
    }
    if (f[6][0] == 0.0) {
        float span = max(maxColor - minColor, 1.0e-20);
        float value = maxColor > minColor
            ? clamp((aValue - minColor) / span, 0.0, 1.0) : 1.0;
        vColor = vec3(value) * lighting;
        vValid = 1.0;
    }
}
