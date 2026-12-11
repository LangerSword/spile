// One workgroup per vocabulary row. Byte addressing handles unaligned GGML blocks.
@group(0) @binding(0) var<storage,read> weights: array<u32>;
@group(0) @binding(1) var<storage,read> x: array<f32>;
@group(0) @binding(2) var<storage,read_write> y: array<f32>;
var<workgroup> partial: array<f32,64>;
fn byte(i:u32)->u32 { return (weights[i/4u] >> (8u*(i%4u))) & 255u; }
fn signed_byte(i:u32)->f32 { return f32(i32(byte(i)^128u)-128); }
fn half_at(i:u32)->f32 { return unpack2x16float(weights[i/4u])[(i/2u)%2u]; }
fn weight(i:u32)->f32 {
    if KIND==0u { return bitcast<f32>(weights[i]); }
    if KIND==1u { return half_at(i*2u); }
    if KIND==2u {
        let b=i/32u*18u;
        let q=(byte(b+2u+i%16u) >> ((i/16u%2u)*4u)) & 15u;
        return half_at(b)*f32(i32(q)-8);
    }
    if KIND==3u {
        let b=i/32u*34u;
        return half_at(b)*signed_byte(b+2u+i%32u);
    }
    if KIND==5u {
        let base=i/256u*176u;
        let j=i/32u%8u;
        let l=i%32u;
        let a=byte(base+4u+j%4u);
        let m=byte(base+8u+j%4u);
        let packed_scale=byte(base+12u+j%4u);
        let sc=select(a&63u,(packed_scale&15u)|((a>>6u)<<4u),j>=4u);
        let mn=select(m&63u,(packed_scale>>4u)|((m>>6u)<<4u),j>=4u);
        let low=(byte(base+48u+j/2u*32u+l)>>(j%2u*4u))&15u;
        let high=(byte(base+16u+l)>>j)&1u;
        return half_at(base)*f32(sc)*f32(low+16u*high)-half_at(base+2u)*f32(mn);
    }
    let b=i/256u*210u;
    let h=i/128u%2u;
    let g=i/32u%4u;
    let lo=byte(b+h*64u+g%2u*32u+i%32u) >> (g/2u*4u);
    let hi=byte(b+128u+h*32u+i%32u) >> (g*2u);
    let q=(lo&15u) | ((hi&3u)<<4u);
    return half_at(b+208u)*signed_byte(b+192u+i/16u%16u)*f32(i32(q)-32);
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group:vec3<u32>, @builtin(local_invocation_index) lane:u32) {
    var sum=0.0;
    if KIND==3u {
        // Four adjacent signed weights share one scale and one activation vector.
        for(var j=lane*4u; j<COLS; j+=256u) {
            let block=(group.x*COLS+j)/32u*34u;
            let off=block+2u+j%32u;
            var packed=weights[off/4u];
            if off%4u!=0u { packed=(packed>>16u)|(weights[off/4u+1u]<<16u); }
            let lanes=bitcast<vec4<i32>>(vec4<u32>(packed)<<vec4<u32>(24,16,8,0))>>vec4<u32>(24);
            let act=vec4<f32>(x[j],x[j+1u],x[j+2u],x[j+3u]);
            sum+=half_at(block)*dot(vec4<f32>(lanes),act);
        }
    } else {
        for(var j=lane; j<COLS; j+=64u) { sum+=weight(group.x*COLS+j)*x[j]; }
    }
    partial[lane]=sum;
    for(var stride=32u; stride>0u; stride/=2u) {
        workgroupBarrier();
        if lane<stride { partial[lane]+=partial[lane+stride]; }
    }
    if lane==0u { y[BASE+group.x]=partial[0]; }
}
