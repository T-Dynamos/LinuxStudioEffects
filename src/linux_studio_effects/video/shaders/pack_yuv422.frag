$HEADER$
uniform float u_width;
uniform float u_is_uyvy;
void main(void) {
    float pair_x = floor(gl_FragCoord.x);
    float u0 = (2.0 * pair_x + 0.5) / u_width;
    float u1 = (2.0 * pair_x + 1.5) / u_width;
    vec3 p0 = texture2D(texture0, vec2(u0, tex_coord0.y)).rgb;
    vec3 p1 = texture2D(texture0, vec2(u1, tex_coord0.y)).rgb;
    float u_avg = 0.5 * (p0.g + p1.g);
    float v_avg = 0.5 * (p0.b + p1.b);
    if (u_is_uyvy > 0.5) {
        gl_FragColor = vec4(u_avg, p0.r, v_avg, p1.r);
    } else {
        gl_FragColor = vec4(p0.r, u_avg, p1.r, v_avg);
    }
}
