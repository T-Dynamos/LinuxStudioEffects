$HEADER$
uniform float u_is_yuv;
void main(void) {
    float a = clamp(texture2D(texture0, tex_coord0).r, 0.0, 1.0);
    if (u_is_yuv > 0.5) {
        gl_FragColor = vec4(a, 128.0 / 255.0, 128.0 / 255.0, 1.0);
    } else {
        gl_FragColor = vec4(a, a, a, 1.0);
    }
}
