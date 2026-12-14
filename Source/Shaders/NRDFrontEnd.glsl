// NRD front-end packing helpers, ported verbatim from NRD.hlsli (v4.18) to GLSL.
// These MUST match the baked shader config: NRD_NORMAL_ENCODING=2
// (R10_G10_B10_A2_UNORM), NRD_ROUGHNESS_ENCODING=1 (SQRT_LINEAR), i.e. the
// "nrd" CMake target's compile definitions. Used by the Stage 3 prepass shaders
// to produce IN_NORMAL_ROUGHNESS / IN_DIFF_RADIANCE_HITDIST /
// IN_SPEC_RADIANCE_HITDIST in the exact layout NRD expects.
#ifndef NRD_FRONTEND_GLSL_H
#define NRD_FRONTEND_GLSL_H

#define NRD_FP16_MAX  65504.0
#define NRD_EPS       1e-6

// RGB -> YCoCg (NRD stores radiance in YCoCg to decorrelate for better temporal stability)
vec3 NRD_LinearToYCoCg( const vec3 color )
{
    return vec3(
        dot( color, vec3( 0.25, 0.5, 0.25 ) ),   // Y
        dot( color, vec3( 0.5, 0.0, -0.5 ) ),    // Co
        dot( color, vec3( -0.25, 0.5, -0.25 ) )  // Cg
    );
}

bool NRD_IsInvalid( const vec3 v )
{
    return any( isnan( v ) ) || any( isinf( v ) );
}

// NORMAL_ENCODING == R10_G10_B10_A2_UNORM: octahedral-like 1010102 packing, with
// roughness and the n.z sign folded into the z-channel. Writes into an
// A2B10G10R10_UNORM_PACK32 image via imageStore (the vec4 is the UNORM value).
vec3 NRD_EncodeNormalRoughness101010( vec3 n, float roughness )
{
    n /= abs( n.x ) + abs( n.y ) + abs( n.z );

    vec3 r;
    r.y = n.y * 0.5 + 0.5;
    r.x = n.x * 0.5 + r.y;
    r.y -= n.x * 0.5;

    // 10 bits is too much for roughness (linear at least), and z must carry the sign
    roughness = max( roughness, 1.5 / 512.0 );
    float s   = n.z < 0 ? -roughness : roughness;
    r.z       = s * 0.5 + 0.5;

    return r;
}

// NRD_FrontEnd_PackNormalAndRoughness with NORMAL_ENCODING=2, ROUGHNESS_ENCODING=1
// (SQRT_LINEAR: pack stores sqrt(linearRoughness)). materialID in .w (0 = none).
vec4 NRD_FrontEnd_PackNormalAndRoughness( const vec3 N, float roughness, float materialID )
{
    // SQRT_LINEAR encode
    roughness = sqrt( clamp( roughness, 0.0, 1.0 ) );

    vec4 p;
    p.xyz = NRD_EncodeNormalRoughness101010( N, roughness );
    p.w   = clamp( materialID / 3.0, 0.0, 1.0 );
    return p;
}

float NRD_GetSpecMagicCurve( const float roughness, const float power )
{
    float f = 1.0 - exp2( -200.0 * roughness * roughness );
    f *= pow( clamp( roughness, 0.0, 1.0 ), power );
    return f;
}

// _REBLUR_GetHitDistanceNormalization(viewZ, hitDistParams, roughness)
float REBLUR_GetHitDistanceNormalization( const float viewZ,
                                          const vec3  hitDistParams,
                                          const float roughness )
{
    const float smc = NRD_GetSpecMagicCurve( roughness, 0.5 );
    return ( hitDistParams.x + abs( viewZ ) * hitDistParams.y ) *
           mix( hitDistParams.z, 1.0, smc );
}

float REBLUR_FrontEnd_GetNormHitDist( const float hitDist,
                                      const float viewZ,
                                      const vec3  hitDistParams,
                                      const float roughness )
{
    const float f = REBLUR_GetHitDistanceNormalization( viewZ, hitDistParams, roughness );
    return clamp( hitDist / max( f, NRD_EPS ), 0.0, 1.0 );
}

// REBLUR_FrontEnd_PackRadianceAndNormHitDist(radiance, normHitDist, sanitize=true)
vec4 REBLUR_FrontEnd_PackRadianceAndNormHitDist( vec3 radiance, float normHitDist )
{
    // sanitize
    if( NRD_IsInvalid( radiance ) )
    {
        radiance = vec3( 0.0 );
    }
    else
    {
        radiance = clamp( radiance, vec3( 0.0 ), vec3( NRD_FP16_MAX ) );
    }
    normHitDist = isnan( normHitDist ) || isinf( normHitDist )
                      ? 0.0
                      : clamp( normHitDist, 0.0, 1.0 );

    return vec4( NRD_LinearToYCoCg( radiance ), normHitDist );
}

#endif // NRD_FRONTEND_GLSL_H
