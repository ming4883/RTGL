// Copyright (c) 2021-2022 Sultim Tsyrendashiev
// 
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// 
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// 
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// For indirect sample
//#extension GL_EXT_shader_16bit_storage : require
//#extension GL_EXT_shader_explicit_arithmetic_types : require

layout (constant_id = 0) const uint maxAlbedoLayerCount = 0;
layout (constant_id = 1) const uint lightmapLayerIndex = 3;
#define MATERIAL_MAX_ALBEDO_LAYERS maxAlbedoLayerCount
#define MATERIAL_LIGHTMAP_LAYER_INDEX lightmapLayerIndex

#define FORCE_EVALBRDF_GGX_LOOSE


#ifndef RT_FORCE_COMPUTE

#define DESC_SET_TLAS 0
#define DESC_SET_FRAMEBUFFERS 1
#define DESC_SET_GLOBAL_UNIFORM 2
#define DESC_SET_VERTEX_DATA 3
#define DESC_SET_TEXTURES 4
#define DESC_SET_RANDOM 5
#define DESC_SET_LIGHT_SOURCES 6
#define DESC_SET_CUBEMAPS 7
#define DESC_SET_RENDER_CUBEMAP 8
#define DESC_SET_RESTIR_INDIRECT 10
#define LIGHT_SAMPLE_METHOD (LIGHT_SAMPLE_METHOD_INDIR)
#include "RaygenCommon.h"
#include "ReservoirIndirect.h"

#else // RT_FORCE_COMPUTE

    #define DESC_SET_FRAMEBUFFERS 1
    #define DESC_SET_GLOBAL_UNIFORM 2
    #define DESC_SET_RESTIR_INDIRECT 10
    #define LIGHT_SAMPLE_METHOD (LIGHT_SAMPLE_METHOD_INDIR)
    #include "ShaderCommonGLSLFunc.h"
    #include "Surface.inl"
    #include "Light.h"
    #include "ReservoirIndirect.h"
    layout( local_size_x = COMPUTE_INDIRECT_FINAL_GROUP_SIZE_X,
            local_size_y = COMPUTE_INDIRECT_FINAL_GROUP_SIZE_Y,
            local_size_z = 1 ) in;

#endif // !RT_FORCE_COMPUTE


#define OPTIMIZE_MEM 1


//------------------------------------------------------------------------------
// Adaptive temporal confidence cap ("duplication maps"), Lin et al. 2026, Sec.5.
//
// Highly correlated neighbourhoods (fireflies spread by reuse) are detected by
// counting, in a 17x17 window, how many reservoirs hold shifted copies of the
// same initial candidate -- i.e. share its sampleId. The count / 288 gives a
// duplication score D, which shrinks the temporal confidence cap:
//      cCap = mix( cCapDefault, cCapMin, pow( D, alpha ) )
// Note this deliberately violates the partition of unity of MIS weights, trading
// a small bias for decorrelation; the paper measures 3.25% mean abs rel bias.
//------------------------------------------------------------------------------
#define ADAPTIVE_M_CAP_ENABLED 1

#define INDIR_DUP_RADIUS          8
#define INDIR_DUP_WINDOW          17                          // 2 * INDIR_DUP_RADIUS + 1
#define INDIR_DUP_NEIGHBOR_COUNT  ( INDIR_DUP_WINDOW * INDIR_DUP_WINDOW - 1 )   // 288, as in the paper

#define INDIR_C_CAP_DEFAULT       20.0
#define INDIR_C_CAP_MIN           1.0
#define INDIR_C_CAP_ALPHA         0.1

#define RANDOM_SALT_LOBE_SELECT 7

// Average Schlick Fresnel reflectance, clamped to [minProb, 0.9]. Shared by
// processIndirect's lobe selection and the oneOverSourcePdf renormalization so
// the sampling probability and the estimator weight cannot drift apart.
float getSpecularLobeProbability( const Surface surf )
{
    const float nv = max( dot( surf.normal, surf.toViewerDir ), 0.0 );
    const vec3  F  = getFresnelSchlick( nv, surf.specularColor );
    // min is capped at 0.9 so the clamp range is never inverted (min <= max)
    // and 1.0 - pSpec cannot reach zero in the diffuse renormalization.
    const float minProb = min( globalUniform.indirSpecLobeMinProb, 0.9 );
    return clamp( getLuminance( F ), minProb, 0.9 );
}

bool useDiffuse( const float roughness )
{
    return roughness >= FAKE_ROUGH_SPECULAR_THRESHOLD;
}

float getDiffuseWeight( float roughness )
{
    return smoothstep( MIN_GGX_ROUGHNESS,
                       FAKE_ROUGH_SPECULAR_THRESHOLD + FAKE_ROUGH_SPECULAR_LENGTH,
                       roughness );
}

// v -- direction to viewer
// n -- surface normal
vec3 getSpecularBounce(const uint seed, uint bounceIndex,
                       const vec3 n, const float roughness, const vec3 surfSpecularColor,
                       const vec3 v, 
                       out float oneOverSourcePdf)
{
#if OPTIMIZE_MEM
    const vec2 u = rnd8_4( seed, RANDOM_SALT_SPEC_BOUNCE( bounceIndex ) ).xy;
#else
    const vec2 u = rndBlueNoise16_2( seed, RANDOM_SALT_SPEC_BOUNCE( bounceIndex ) );
#endif
    return sampleSmithGGX( n, v, roughness, u[ 0 ], u[ 1 ], oneOverSourcePdf );
}

// n -- surface normal
vec3 getDiffuseBounce(const uint seed, uint bounceIndex, const vec3 n, out float oneOverSourcePdf)
{
#if OPTIMIZE_MEM
    const vec2 u = rnd8_4( seed, RANDOM_SALT_DIFF_BOUNCE( bounceIndex ) ).xy;
#else
    const vec2 u = rndBlueNoise16_2( seed, RANDOM_SALT_DIFF_BOUNCE( bounceIndex ) );
#endif
    return sampleLambertian( n, u[ 0 ], u[ 1 ], oneOverSourcePdf );
}

#ifndef RT_FORCE_COMPUTE

#define FIRST_BOUNCE_MIP_BIAS 0
#define SECOND_BOUNCE_MIP_BIAS 32

Surface traceBounce(const vec3 originPosition, float originRoughness, uint originInstCustomIndex,
                    const vec3 bounceDir, float bounceMipBias, out vec3 out_emission)
{
    const ShPayload p = traceIndirectRay(originInstCustomIndex, originPosition, bounceDir); 

    if (doesPayloadContainSky(p) || (globalUniform.skyType != SKY_TYPE_RASTERIZED_GEOMETRY && !doesPayloadContainHitInfo(p)))
    {
        Surface s;
        s.isSky = true;
        return s;
    }

    if (!doesPayloadContainHitInfo(p))
    {
        Surface s;
        s.position = originPosition + bounceDir * MAX_RAY_LENGTH;
        s.instCustomIndex = 0;
        s.normal = vec3(0.0, 0.0, 1.0);
        s.roughness = 1.0;
        s.albedo = vec3(0.0);
        s.isSky = false;
        s.specularColor = vec3(0.0);
        s.toViewerDir = -bounceDir;
        out_emission = vec3(0.0);
        return s;
    }

    return hitInfoToSurface_Indirect(
        getHitInfoBounce(p, originPosition, originRoughness, bounceMipBias, out_emission), 
        bounceDir);
}

vec3 processSecondDiffuseBounce(const uint seed, const Surface surf, const vec3 bounceDir, float oneOverPdf)
{
    vec3 emis;
    const Surface hitSurf = traceBounce(surf.position + surf.normal * 0.01,
                                        surf.roughness,
                                        surf.instCustomIndex,
                                        bounceDir,
                                        SECOND_BOUNCE_MIP_BIAS,
                                        emis);
    // Le already baked into emis by HitInfo.inl; no GI-only multiplier.
    if (hitSurf.isSky)
    {
        return getSky(bounceDir) * oneOverPdf;
    }

    // calculate direct illumination in a hit position
    const vec3 diffuse = processDirectIllumination(seed, hitSurf, 2);

    // Emissive radiance is outgoing light emitted by the surface itself; it
    // must NOT be attenuated by its base color (unlike incoming `diffuse`
    // irradiance, which is). Otherwise a glowing fixture seen in an indirect
    // bounce / reflection is darkened twice (HitInfo.inl already folds albedo
    // into `emission` for the no-`_e`-texture fallback).
    return (emis + diffuse * hitSurf.albedo) * oneOverPdf;
}

SampleIndirect processIndirect( const uint seed, const Surface surf, out float oneOverSourcePdf )
{
    // Legacy single-lobe estimator (FAKE_ROUGH_SPECULAR_THRESHOLD hack):
    // one bounce, one BRDF, chosen by a hard roughness cut. Kept intact for
    // the A/B when globalUniform.indirTwoLobeEnable == 0.
    const bool twoLobe = globalUniform.indirTwoLobeEnable != 0u;
    uint lobe = INDIR_LOBE_DIFFUSE;

    if( !twoLobe && useDiffuse( surf.roughness ) )
    {
        lobe = INDIR_LOBE_DIFFUSE;
    }
    else if( !twoLobe )
    {
        lobe = INDIR_LOBE_SPECULAR;
    }
    else
    {
        const float pSpec = getSpecularLobeProbability( surf );
        lobe = ( rnd16( seed, RANDOM_SALT_LOBE_SELECT ) < pSpec )
                   ? INDIR_LOBE_SPECULAR
                   : INDIR_LOBE_DIFFUSE;
    }

    vec3 bounceDir;

    if( lobe == INDIR_LOBE_DIFFUSE )
    {
        bounceDir = getDiffuseBounce( seed, 1, surf.normal, oneOverSourcePdf );
        if( twoLobe )
        {
            oneOverSourcePdf /= ( 1.0 - getSpecularLobeProbability( surf ) );
        }
    }
    else
    {
        bounceDir = getSpecularBounce( seed,
                                    1,
                                    surf.normal,
                                    surf.roughness,
                                    surf.specularColor,
                                    surf.toViewerDir,
                                    oneOverSourcePdf );

        // swap to the common domain
        float oneOverDiffusePdf;
        {
            float z           = dot( bounceDir, surf.normal );
            oneOverDiffusePdf = z / M_PI;
        }
        oneOverSourcePdf *= oneOverDiffusePdf;
        if( twoLobe )
        {
            oneOverSourcePdf /= getSpecularLobeProbability( surf );
        }
    }

    vec3 emis;
    const Surface hitSurf = traceBounce(surf.position + surf.normal * 0.01, 
                                        surf.roughness, 
                                        surf.instCustomIndex, 
                                        bounceDir, 
                                        FIRST_BOUNCE_MIP_BIAS,
                                        emis);
    // Intrinsic emissive radiance Le is already baked into `emis` by
    // HitInfo.inl (tr.emissiveRadiance); no separate GI boost here.
    if (hitSurf.isSky)
    {
        SampleIndirect s = createSampleIndirect( //
            surf.position + bounceDir * MAX_RAY_LENGTH,
            -bounceDir,
            getSky( bounceDir ) );
        return s;
    }

    // calculate direct diffuse illumination in a hit position
    vec3 diffuse = processDirectIllumination(seed, hitSurf, 1);

    // TODO: investigate why uncommenting this makes diffuse very red
    // if( globalUniform.indirSecondBounce != 0 )
    {
        float oneOverPdf_Second;
        const vec3 bounceDir_Second = getDiffuseBounce(seed, 2, hitSurf.normal, oneOverPdf_Second);

        diffuse += processSecondDiffuseBounce(seed, 
                                              hitSurf,
                                              bounceDir_Second,
                                              oneOverPdf_Second);
    }

    SampleIndirect s = createSampleIndirect( //
        hitSurf.position,
        hitSurf.normal,
        emis + diffuse * hitSurf.albedo );
    return s;
}
#endif // !RT_FORCE_COMPUTE

vec3 shade(const Surface surf, const SampleIndirect indir, float oneOverPdf, const uint lobe)
{
    vec3  l  = safeNormalize2( unpackSampleIndirectPosition( indir ) - surf.position, vec3( 0 ) );
    float nl = dot(surf.normal, l);

    if (nl <= 0)
    {
        return vec3(0);
    }

    const vec3 radiance = decodeE5B9G9R9( indir.radianceE5 );

    if( lobe == INDIR_LOBE_DIFFUSE )
    {
        return oneOverPdf * nl * radiance * evalBRDFLambertian(1.0);
    }
    else
    {
        return oneOverPdf * nl * radiance * evalBRDFSmithGGX(surf.normal, surf.toViewerDir, l, surf.roughness, surf.specularColor);
    }
}

float targetPdfForIndirectSample(const SampleIndirect s)
{
    return getLuminance( decodeE5B9G9R9( s.radianceE5 ) );
}

bool testSurfaceForReuseIndirect(
    const ivec3 curChRenderArea, const ivec2 otherPix,
    float curDepth, float otherDepth,
    const vec3 curNormal, const vec3 otherNormal)
{
    const float DepthThreshold = 0.05;
    const float NormalThreshold = 0.0;

    return 
        testPixInRenderArea(otherPix, curChRenderArea) &&
        (abs(curDepth - otherDepth) / abs(curDepth) < DepthThreshold) &&
        (dot(curNormal, otherNormal) > NormalThreshold);
}



// O1: temporal loop breaks on the first accepted sample, so extra attempts
// only cost work when reprojection/antilag rejects. Give rotation frames a few
// retries at the wider TEMPORAL_RADIUS_INDIR_MAX instead of giving up at once.
#define TEMPORAL_SAMPLES_INDIR    3
#define TEMPORAL_RADIUS_INDIR_MAX 8.0

// O1 A/B probe (2026-12-22): raise effective indirect sample count before
// denoising. Baseline SPATIAL_SAMPLES_INDIR=2 with int(2*reuseWeight) yields
// 0-2 spatial reuse taps per pixel, so a 1-spp indirect estimate reaches the
// denoiser almost raw. B1 (world-anchored seed) proved anchoring alone cannot
// reduce noise magnitude; the number of independent samples must go up.
#define SPATIAL_SAMPLES_INDIR 6
#define SPATIAL_RADIUS_INDIR  mix( 2.0, 8.0, clamp( globalUniform.renderHeight / 1080.0, 0.0, 1.0 ) ) 

#define DEBUG_TRACE_BIAS_CORRECT_RAY 0



#ifdef RT_RAYGEN_INDIRECT_INIT
void main()
{
    const ivec2 pix = ivec2(gl_LaunchIDEXT.xy);
    const uint seed = getRandomSeed(pix, globalUniform.frameId);
    uint salt = RANDOM_SALT_RESAMPLE_INDIRECT_BASE;

    Surface surf = fetchGbufferSurface(pix);
    surf.position += surf.toViewerDir * RAY_ORIGIN_LEAK_BIAS;

    if (surf.isSky)
    {
        restirIndirect_StoreInitialSample( pix, emptySampleIndirect(), 0.0 );
        return;
    }

    float          oneOverSourcePdf;
    SampleIndirect initial = processIndirect( seed, surf, oneOverSourcePdf );

    restirIndirect_StoreInitialSample( pix, initial, oneOverSourcePdf );
}
#endif // RT_RAYGEN_INDIRECT_INIT



#ifdef RT_RAYGEN_INDIRECT_FINAL

// sampleId tile for the 17x17 duplication window. The FINAL pass only exists as
// a compute shader (RT_FORCE_COMPUTE), so workgroup storage is available here.
#define INDIR_DUP_TILE_WIDTH ( INDIR_DUP_RADIUS + COMPUTE_INDIRECT_FINAL_GROUP_SIZE_X + INDIR_DUP_RADIUS )

shared uint g_indirSampleIdTile[ INDIR_DUP_TILE_WIDTH * INDIR_DUP_TILE_WIDTH ];

void preloadSampleIdTile()
{
    const ivec2 base        = ivec2( gl_WorkGroupID.xy ) * ivec2( COMPUTE_INDIRECT_FINAL_GROUP_SIZE_X, COMPUTE_INDIRECT_FINAL_GROUP_SIZE_Y ) - ivec2( INDIR_DUP_RADIUS );
    const int   threadIndex = int( gl_LocalInvocationIndex );
    const int   sharedCount = INDIR_DUP_TILE_WIDTH * INDIR_DUP_TILE_WIDTH;
    const int   threadCount = COMPUTE_INDIRECT_FINAL_GROUP_SIZE_X * COMPUTE_INDIRECT_FINAL_GROUP_SIZE_Y;

    for( int i = threadIndex; i < sharedCount; i += threadCount )
    {
        const ivec2 sp = ivec2( i % INDIR_DUP_TILE_WIDTH, i / INDIR_DUP_TILE_WIDTH );
        g_indirSampleIdTile[ i ] = restirIndirect_LoadSampleId_Prev( base + sp );
    }
}

// Fraction of the 17x17 neighbourhood around `pix` that shares `sampleId`.
// Returns 0 when `pix` falls outside this workgroup's loaded tile.
float getIndirDuplicationScore( const ivec2 pix, const uint sampleId )
{
    const ivec2 base  = ivec2( gl_WorkGroupID.xy ) * ivec2( COMPUTE_INDIRECT_FINAL_GROUP_SIZE_X, COMPUTE_INDIRECT_FINAL_GROUP_SIZE_Y ) - ivec2( INDIR_DUP_RADIUS );
    const ivec2 local = pix - base;

    if( local.x < INDIR_DUP_RADIUS || local.y < INDIR_DUP_RADIUS ||
        local.x >= INDIR_DUP_RADIUS + COMPUTE_INDIRECT_FINAL_GROUP_SIZE_X ||
        local.y >= INDIR_DUP_RADIUS + COMPUTE_INDIRECT_FINAL_GROUP_SIZE_Y )
    {
        return 0.0;
    }

    int hits = 0;

    for( int dy = -INDIR_DUP_RADIUS; dy <= INDIR_DUP_RADIUS; dy++ )
    {
        for( int dx = -INDIR_DUP_RADIUS; dx <= INDIR_DUP_RADIUS; dx++ )
        {
            if( dx == 0 && dy == 0 )
            {
                continue;
            }

            const uint other = g_indirSampleIdTile[ ( local.y + dy ) * INDIR_DUP_TILE_WIDTH + ( local.x + dx ) ];

            if( ( other & ~INDIR_LOBE_BIT ) == ( sampleId & ~INDIR_LOBE_BIT ) )
            {
                hits++;
            }
        }
    }

    return clamp( float( hits ) / float( INDIR_DUP_NEIGHBOR_COUNT ), 0.0, 1.0 );
}

ReservoirIndirect loadInitialSampleAsReservoir( const ivec2 pix )
{
    float          oneOverSourcePdf;
    SampleIndirect s         = restirIndirect_LoadInitialSample( pix, oneOverSourcePdf );
    float          targetPdf = targetPdfForIndirectSample( s );

    // The lobe is a deterministic function of (pix, frameId), identical to the
    // INIT pass's processIndirect selection -- no extra storage needed.
    uint lobe = INDIR_LOBE_DIFFUSE;
    if( globalUniform.indirTwoLobeEnable != 0u )
    {
        const uint   seed   = getRandomSeed( pix, globalUniform.frameId );
        const Surface surf  = fetchGbufferSurface( pix );
        const float  pSpec  = getSpecularLobeProbability( surf );
        lobe = ( rnd16( seed, RANDOM_SALT_LOBE_SELECT ) < pSpec )
                   ? INDIR_LOBE_SPECULAR : INDIR_LOBE_DIFFUSE;
    }
    else if( !useDiffuse( texelFetch( framebufMetallicRoughness_Sampler, pix, 0 ).g ) )
    {
        lobe = INDIR_LOBE_SPECULAR;
    }

    const uint id = indirWithLobe( indirectSampleId( pix, globalUniform.frameId ), lobe );

    ReservoirIndirect r = emptyReservoirIndirect();
    updateReservoirIndirect( r, s, targetPdf, oneOverSourcePdf, 0.5, id );
    return r;
}

void main()
{
#ifndef RT_FORCE_COMPUTE
    const ivec2 pix  = ivec2( gl_LaunchIDEXT.xy );
#else
    const ivec2 pix = ivec2( gl_GlobalInvocationID.xy );
#endif
    const uint  seed = getRandomSeed( pix, globalUniform.frameId );
    uint        salt = RANDOM_SALT_RESAMPLE_INDIRECT_BASE;

    Surface surf = fetchGbufferSurface( pix );
#ifndef RT_FORCE_COMPUTE
    surf.position += surf.toViewerDir * RAY_ORIGIN_LEAK_BIAS;
#endif

    // must run before any early return: barrier() needs uniform control flow
    preloadSampleIdTile();
    barrier();

    if( surf.isSky )
    {
        return;
    }


    ReservoirIndirect combined = loadInitialSampleAsReservoir( pix );


    // assuming that pix is checkerboarded
    const ivec3 chRenderArea = getCheckerboardedRenderArea( pix );
    const float motionZ           = texelFetch( framebufMotion_Sampler, pix, 0 ).z;
    const float depthCur          = texelFetch( framebufDepthWorld_Sampler, pix, 0 ).r;
    const vec2  posPrev           = getPrevScreenPos( framebufMotion_Sampler, pix );

    // Reuse heuristics were calibrated for the single-lobe estimator, where
    // getDiffuseWeight(roughness) reduced spatial/temporal search on smooth
    // (specular) surfaces. In two-lobe mode every pixel can emit a diffuse
    // lobe regardless of roughness, so gate by the Fresnel diffuse probability
    // instead; otherwise smooth metals get int(2*0.1)=0 spatial samples and
    // diffuse-lobe radiance never gets reused. Legacy mode keeps the original
    // roughness-based weight exactly.
    const float reuseWeight = ( globalUniform.indirTwoLobeEnable != 0u )
        ? ( 1.0 - getSpecularLobeProbability( surf ) )
        : getDiffuseWeight( surf.roughness );
    int spatialSamplesCount = int( SPATIAL_SAMPLES_INDIR * reuseWeight );


    for( int pixIndex = 0; pixIndex < TEMPORAL_SAMPLES_INDIR; pixIndex++ )
    {
        // TODO: need low discrepancy noise
        ivec2 pp;
        {
            vec2 rndOffset = rnd8_4( seed, salt++ ).xy * 2.0 - 1.0;
            rndOffset *= square( reuseWeight );

            pp = ivec2( floor( posPrev +
                               rndOffset * ( pixIndex == 0 ? 0.5 : TEMPORAL_RADIUS_INDIR_MAX ) ) );
        }

        {
            if( isSkyPix( pp ) )
            {
                continue;
            }
        }
        {
            const float depthPrev  = texelFetch( framebufDepthWorld_Prev_Sampler, pp, 0 ).r;
            const vec3  normalPrev = texelFetchNormal_Prev( pp );

            if( !testSurfaceForReuseIndirect(
                    chRenderArea, pp, depthCur, depthPrev - motionZ, surf.normal, normalPrev ) )
            {
                continue;
            }
        }
        {
            const float antilagAlpha_Indir = texelFetch(
                framebufDISGradientHistory_Sampler, pp / COMPUTE_ASVGF_STRATA_SIZE, 0 )[ 1 ];

            // O1: baseline 0.25 discarded temporal reservoirs on most
            // rotation frames (gradDIS[1] is genuinely large there), removing
            // the only multi-frame sample accumulation before SVGF. Relax to
            // 0.75 so only near-certain lighting changes reject history.
            if( antilagAlpha_Indir > 0.75 )
            {
                continue;
            }
        }

        ReservoirIndirect temporal = restirIndirect_LoadReservoir_Prev( pp );

        uint temporalCap = uint( INDIR_C_CAP_DEFAULT );

#if ADAPTIVE_M_CAP_ENABLED
        {
            const float D = getIndirDuplicationScore( pp, temporal.sampleId );
            const float cCap = mix( INDIR_C_CAP_DEFAULT,
                                    INDIR_C_CAP_MIN,
                                    pow( D, INDIR_C_CAP_ALPHA ) );

            temporalCap = uint( max( cCap, 1.0 ) );
        }
#endif

        // renormalize to prevent precision problems
        normalizeReservoirIndirect( temporal, temporalCap );

        float rnd = rnd16( seed, salt++ );
        updateCombinedReservoirIndirect( combined, temporal, rnd );

        break;
    }



    {
        uint nobiasM = combined.M; 

        for( int pixIndex = 0; pixIndex < spatialSamplesCount; pixIndex++ )
        {
            // TODO: need low discrepancy noise
            ivec2 pp;
            {
#if OPTIMIZE_MEM
                vec2 rndOffset = rnd16_2( seed, salt++ ) * 2.0 - 1.0;
#else
                vec2 rndOffset = rndBlueNoise16_2( seed, salt++ ) * 2.0 - 1.0;
#endif
                pp = pix + ivec2( rndOffset * SPATIAL_RADIUS_INDIR );
            }

            {
                if( isSkyPix( pp ) )
                {
                    continue;
                }

                const float depthOther  = texelFetch( framebufDepthWorld_Sampler, pp, 0 ).r;
                const vec3  normalOther = texelFetchNormal( pp );

                if( !testSurfaceForReuseIndirect(
                        chRenderArea, pp, depthCur, depthOther, surf.normal, normalOther ) )
                {
                    continue;
                }
            }

            ReservoirIndirect reservoir_q = loadInitialSampleAsReservoir( pp );

            float oneOverJacobian;
            {
                const vec3 x1_r = surf.position;
                const vec3 x1_q = texelFetch( framebufSurfacePosition_Sampler, pp, 0 ).xyz;

                const vec3 x2_q = unpackSampleIndirectPosition( reservoir_q.selected );
                const vec3 n2_q = decodeNormal( reservoir_q.selected.normalPacked );

                const DirectionAndLength phi_r = calcDirectionAndLengthSafe( x2_q, x1_r );
                const DirectionAndLength phi_q = calcDirectionAndLengthSafe( x2_q, x1_q );

                oneOverJacobian =
                    safePositiveRcp( getGeometryFactorClamped( n2_q, phi_r.dir, phi_r.len ) ) *
                    getGeometryFactorClamped( n2_q, phi_q.dir, phi_q.len );

    #if SHIPPING_HACK
                oneOverJacobian = clamp( oneOverJacobian, 0.0, 1.0 );
    #endif
            }

            float targetPdf_curSurf = 0.0;

#if DEBUG_TRACE_BIAS_CORRECT_RAY
            if( !traceShadowRay(
                    surf.instCustomIndex, surf.position, reservoir_q.selected.position, false ) )
#endif
            {
                targetPdf_curSurf =
                    targetPdfForIndirectSample( reservoir_q.selected ) * oneOverJacobian;
            }
#if OPTIMIZE_MEM
            float rnd = rnd16( seed, salt++ );
#else
            float rnd = rndBlueNoise32( seed, salt++ );
#endif
            updateCombinedReservoirIndirect_newSurf(
                combined, reservoir_q, targetPdf_curSurf, rnd );

            if( targetPdf_curSurf > 0.0 )
            {
                nobiasM += reservoir_q.M;
            }
        }

        combined.M = nobiasM;
    }

    restirIndirect_StoreReservoir( pix, combined );



    // The selected sample's lobe travels in the top bit of sampleId (set by
    // loadInitialSampleAsReservoir, carried through temporal/spatial reuse).
    // In legacy mode the ORIGINAL roughness-based semantics are kept for the
    // BRDF and the denoiser channel (the new demodulation clamp still applies).
    const bool twoLobe     = globalUniform.indirTwoLobeEnable != 0u;
    const uint selectedLobe = indirGetLobe( combined.sampleId );
    const bool isSpecLobe   = selectedLobe == INDIR_LOBE_SPECULAR;
    const uint shadingLobe  = twoLobe ? selectedLobe
                                     : ( useDiffuse( surf.roughness )
                                             ? INDIR_LOBE_DIFFUSE : INDIR_LOBE_SPECULAR );
    const bool specChannel  = twoLobe ? isSpecLobe : !useDiffuse( surf.roughness );

    // not const: may be clamped by the firefly suppression below
    vec3 indirRadiance =
        shade( surf, combined.selected, calcSelectedSampleWeightIndirect( combined ), shadingLobe );

    const vec3 surfToHitPoint = unpackSampleIndirectPosition( combined.selected ) - surf.position;
    // Q2RTX-style firefly suppression at the shading point. This is the main
    // defence against emissive-driven fireflies: a high intrinsic emissive
    // radiance (tr.emissiveRadiance) makes indirect samples that hit a glowing
    // whole neighbourhood can be contaminated at once -- in that case the spatial
    // anti-firefly filter (which clamps to neighbour min/max) has nothing clean to
    // clamp against, so the outlier must be removed here instead.
    if( globalUniform.clampIndirect > 0.0 )
    {
        indirRadiance = clampOutputRadiance( indirRadiance, globalUniform.clampIndirect );
    }

    {
        const vec3 direct = texelFetchUnfilteredSpecular( pix );
        // save indirect hit distance, if brighter than the direct light
        // dominant channel: a red indirect bounce must be able to outrank the
        // direct term even though its luminance is low
        if( getMaxChannel( direct ) < getMaxChannel( indirRadiance ) )
        {
            imageStore(
                framebufViewDirection, pix, vec4( -surf.toViewerDir, length( surfToHitPoint ) ) );
        }


        // Demodulate for denoising. In two-lobe mode the sample's LOBE decides
        // which channel it belongs to (not the surface roughness): a GGX bounce
        // goes to the specular channel, a Lambert bounce to the indirect
        // (diffuse) channel. This makes the two disjoint, which is the missing
        // piece that the FAKE_ROUGH_SPECULAR_THRESHOLD hack approximated.
        vec3 totalSpec = direct;
        if( specChannel )
        {
            // demodulateSpecular divides by max(0.01, specularColor): for a
            // dielectric (F0=0.04) this amplifies by up to 25x AFTER the
            // shading-point clampIndirect. Mirror RtRaygenDirect.rgen, which
            // clamps before demodulating, so a boosted emissive bounce cannot
            // seed a ~12500 radiance outlier in the specular denoiser channel.
            vec3 demod = demodulateSpecular( indirRadiance, surf.specularColor );
            if( globalUniform.clampSpecular > 0.0 )
            {
                demod = clampOutputRadiance( demod, globalUniform.clampSpecular );
            }
            totalSpec += demod;
        }
        imageStoreUnfilteredSpecular( pix, totalSpec );
    }

    {
        // Legacy path wrote specular-lobe radiance here unconditionally; in
        // two-lobe mode each sample lands in exactly one channel instead.
        imageStoreUnfilteredIndir( pix, ( twoLobe && isSpecLobe ) ? vec3( 0.0 ) : indirRadiance );
    }
}
#endif // RT_RAYGEN_INDIRECT_FINAL
