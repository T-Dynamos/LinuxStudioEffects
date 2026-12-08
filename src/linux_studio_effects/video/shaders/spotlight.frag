$HEADER$
uniform vec2 u_center;
uniform float u_radius;
uniform float u_darkness;
uniform float u_boost;
uniform float u_is_yuv;
uniform vec2 u_res;
void main(void) {
    vec3 c = texture2D(texture0, tex_coord0).rgb;
    float aspect = u_res.x / max(u_res.y, 1.0);
    vec2 d = (tex_coord0 - u_center) * vec2(aspect, 1.0);
    float dist = length(d);
    float mask = 1.0 - smoothstep(u_radius * 0.45, u_radius, dist);
    float gain = mix(1.0 - u_darkness, u_boost, mask);
    if (u_is_yuv > 0.5) {
        gl_FragColor = vec4(clamp(c.r * gain, 0.0, 1.0), c.g, c.b, 1.0);
    } else {
        gl_FragColor = vec4(clamp(c * gain, 0.0, 1.0), 1.0);
    }
}
