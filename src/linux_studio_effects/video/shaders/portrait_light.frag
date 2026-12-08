$HEADER$
uniform sampler2D u_light;
uniform float u_is_yuv;
uniform float u_vis;
uniform float u_intensity;
uniform float u_ambient;
uniform vec3 u_light_color;
uniform float u_show_ball;
uniform vec2 u_ball_pos;
uniform vec2 u_res;
void main(void) {
    float lm = texture2D(u_light, tex_coord0).r;
    if (u_vis > 0.5) {
        float v = clamp(lm / max(u_intensity, 1.0), 0.0, 1.0);
        if (u_is_yuv > 0.5) {
            gl_FragColor = vec4(v, 128.0 / 255.0, 128.0 / 255.0, 1.0);
        } else {
            gl_FragColor = vec4(v, v, v, 1.0);
        }
        return;
    }
    vec3 c = texture2D(texture0, tex_coord0).rgb;
    vec3 out_c;
    if (u_is_yuv > 0.5) {
        float y = clamp(c.r * lm, 0.0, 1.0);
        out_c = vec3(y, c.g, c.b);
    } else {
        float delta = max(lm - u_ambient, 0.0);
        float common = min(lm, u_ambient);
        vec3 gain = vec3(common) + delta * u_light_color;
        out_c = clamp(c * gain, 0.0, 1.0);
    }
    if (u_show_ball > 0.5) {
        vec2 px = tex_coord0 * u_res;
        vec2 bp = u_ball_pos * u_res;
        float dist = length(px - bp);
        float rad = max(14.0, 0.025 * min(u_res.x, u_res.y));
        float fill = 1.0 - smoothstep(rad * 0.65, rad, dist);
        float ring = smoothstep(rad - 2.0, rad, dist) * (1.0 - smoothstep(rad, rad + 2.0, dist));
        vec3 ball_col = (u_is_yuv > 0.5) ? vec3(0.95, 0.45, 0.55) : u_light_color;
        out_c = mix(out_c, ball_col, clamp(fill * 0.85, 0.0, 1.0));
        out_c = mix(out_c, vec3(1.0, 0.5, 0.5), clamp(ring * 0.9, 0.0, 1.0));
    }
    gl_FragColor = vec4(out_c, 1.0);
}
