$HEADER$
uniform sampler2D u_target;
uniform float u_blend;
void main(void) {
    float prev_a = texture2D(texture0, tex_coord0).r;
    float tgt_a = texture2D(u_target, tex_coord0).r;
    float a = clamp(mix(prev_a, tgt_a, clamp(u_blend, 0.0, 1.0)), 0.0, 1.0);
    gl_FragColor = vec4(a, a, a, 1.0);
}
