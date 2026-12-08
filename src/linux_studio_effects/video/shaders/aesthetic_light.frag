$HEADER$
uniform sampler2D u_base;
uniform sampler2D u_key;
uniform sampler2D u_light;
uniform float u_is_yuv;
uniform float u_vis;
uniform float u_intensity;
uniform vec3 u_shadow_color;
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
    float base_v = texture2D(u_base, tex_coord0).r;
    float key_v = texture2D(u_key, tex_coord0).r;
    vec3 out_c;
    if (u_is_yuv > 0.5) {
        float sc_y = 0.299 * u_shadow_color.r + 0.587 * u_shadow_color.g + 0.114 * u_shadow_color.b;
        float lc_y = 0.299 * u_light_color.r + 0.587 * u_light_color.g + 0.114 * u_light_color.b;
        float y_gain = base_v * sc_y + key_v * lc_y;
        float y_lit = clamp(c.r * y_gain, 0.0, 1.0);
        float r_pair = base_v * u_shadow_color.r + key_v * u_light_color.r;
        float b_pair = base_v * u_shadow_color.b + key_v * u_light_color.b;
        float du = (b_pair - y_gain) * (64.0 / 255.0) * y_lit;
        float dv = (r_pair - y_gain) * (64.0 / 255.0) * y_lit;
        out_c = vec3(y_lit, clamp(c.g + du, 0.0, 1.0), clamp(c.b + dv, 0.0, 1.0));
    } else {
        vec3 gain = base_v * u_shadow_color + key_v * u_light_color;
        out_c = clamp(c * gain, 0.0, 1.0);
    }
    if (u_show_ball > 0.5) {
        vec2 px = tex_coord0 * u_res;
        vec2 bp = u_ball_pos * u_res;
        float dist = length(px - bp);
        float rad = max(14.0, 0.025 * min(u_res.x, u_res.y));
        float fill = 1.0 - smoothstep(rad * 0.65, rad, dist);
        vec3 ball_col = (u_is_yuv > 0.5) ? vec3(0.95, 0.45, 0.55) : u_light_color;
        out_c = mix(out_c, ball_col, clamp(fill * 0.85, 0.0, 1.0));
    }
    gl_FragColor = vec4(out_c, 1.0);
}
