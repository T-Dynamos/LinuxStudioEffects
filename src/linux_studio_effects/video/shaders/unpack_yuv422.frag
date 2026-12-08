$HEADER$
uniform float u_width;
uniform float u_is_uyvy;
void main(void) {
    float ix = floor(gl_FragCoord.x);
    float pair_x = floor(ix * 0.5);
    float pair_u = (pair_x + 0.5) / (u_width * 0.5);
    vec4 p = texture2D(texture0, vec2(pair_u, tex_coord0.y));
    bool is_odd = mod(ix, 2.0) > 0.5;
    float y;
    float u;
    float v;
    if (u_is_uyvy > 0.5) {
        u = p.r;
        v = p.b;
        y = is_odd ? p.a : p.g;
    } else {
        u = p.g;
        v = p.a;
        y = is_odd ? p.b : p.r;
    }
    gl_FragColor = vec4(y, u, v, 1.0);
}
