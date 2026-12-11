// D, K, V, T and EPS are specialized per model. K,V count heads.
@group(0) @binding(0) var<storage,read> proj: array<f32>;
@group(0) @binding(1) var<storage,read> params: array<f32>;
@group(0) @binding(2) var<storage,read_write> history: array<f32>;
@group(0) @binding(3) var<storage,read_write> qkv: array<f32>;
@group(0) @binding(4) var<storage,read_write> state: array<f32>;
@group(0) @binding(5) var<storage,read_write> output_v: array<f32>;
@group(0) @binding(6) var<storage,read> factors: array<f32>;
const C = (2u*K+V)*D;
var<workgroup> tmp: array<f32,D>;
fn reduce(i:u32, val:f32)->f32 {
    tmp[i]=val;
    for(var n=D/2u;n>0u;n/=2u){
        workgroupBarrier();
        if i<n {tmp[i]+=tmp[i+n];}
    }
    workgroupBarrier();
    let total=tmp[0];
    workgroupBarrier();
    return total;
}
@compute @workgroup_size(D)
fn conv(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) i:u32){
    let c=g.x*D+i;
    let b=c*(T-1u);
    var a=0.0;
    for(var t=0u;t<T-1u;t++){
        a+=params[c*T+t]*history[b+t];
        if t>0u {history[b+t-1u]=history[b+t];}
    }
    a+=proj[c]*params[c*T+T-1u];
    history[b+T-2u]=proj[c];
    var val=a/(1.0+exp(-a));
    let norm=reduce(i,val*val);
    if g.x<2u*K {val*=inverseSqrt(norm+EPS);}
    if g.x<K {val*=inverseSqrt(f32(D));}
    qkv[c]=val;
}
@compute @workgroup_size(D)
fn update(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) i:u32){
    let h=g.x/D;
    let j=(h%K)*D+i;
    let idx=g.x*D+i;
    let key=qkv[K*D+j];
    let old=state[idx]*factors[V+h];
    let prediction=reduce(i,old*key);
    let next=old+(qkv[2u*K*D+g.x]-prediction)*factors[h]*key;
    state[idx]=next;
    let value=reduce(i,next*qkv[j]);
    if i==0u {output_v[g.x]=value;}
}
@compute @workgroup_size(D)
fn gate(@builtin(workgroup_id) g:vec3<u32>,@builtin(local_invocation_index) i:u32){
    let j=g.x*D+i;
    let a=output_v[j];
    let inv=inverseSqrt(reduce(i,a*a)/f32(D)+EPS);
    output_v[j]=a*inv*params[C*T+i]/(1.0+exp(-proj[C+j]));
}
