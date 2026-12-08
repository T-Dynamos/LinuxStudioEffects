$HEADER$
uniform sampler2D u_mask;
uniform float u_thresh;
uniform float u_scale;
void main(void) {
    vec3 c = texture2D(texture0, tex_coord0).rgb;
    float m = texture2D(u_mask, tex_coord0).r;
    float w = clamp((m - u_thresh) * u_scale, 0.0, 1.0) * 0.999 + 0.001;
    gl_FragColor = vec4(c * w, w);
}
