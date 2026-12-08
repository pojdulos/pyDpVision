#version 330 core

layout(location = 0) in vec3  a_position;
layout(location = 1) in vec2  a_values;   // x = range [m], y = intensity
layout(location = 2) in vec3  a_rgb;
layout(location = 3) in float a_footprint;

uniform mat4  u_mvp;
uniform mat4  u_mv;
uniform float u_ang_step_rad;
uniform float u_splat_scale;
uniform float u_focal_y;
uniform float u_viewport_h;
uniform bool  u_orthographic;
uniform bool  u_cartesian;

out float v_range;
out float v_intensity;
out vec3  v_rgb;

void main()
{
    gl_Position = u_mvp * vec4(a_position, 1.0);

    v_range     = a_values.x;
    v_intensity = a_values.y;
    v_rgb       = a_rgb;

    // eye-space Z for perspective-correct splat size
    vec4 eye_pos = u_mv * vec4(a_position, 1.0);
    float depth  = max(-eye_pos.z, 0.001);

    // The full modelview includes scene, display-unit and camera transforms.
    // Its determinant gives volume-equivalent scale, including nested scales.
    // GL_POINTS remain circular under nonuniform scaling by explicit policy.
    float local_to_eye_scale = pow(abs(determinant(mat3(u_mv))), 0.3333333333);
    float source_footprint = u_cartesian
                           ? a_footprint
                           : a_values.x * u_ang_step_rad;
    float world_radius = source_footprint * u_splat_scale * local_to_eye_scale;
    float depth_scale = u_orthographic ? 1.0 : 1.0 / depth;
    float size_px = u_focal_y * u_viewport_h * world_radius * depth_scale;
    gl_PointSize = clamp(size_px, 1.0, 200.0);
}
