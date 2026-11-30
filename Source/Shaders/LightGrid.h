// Copyright (c) 2022 Sultim Tsyrendashiev
// RT light grid: camera-centred cascades (clipmap) + deterministic streaming top-N.
// Pure helpers only (no descriptor/buffer references): every shader that includes
// this header defines DESC_SET_GLOBAL_UNIFORM and includes ShaderCommonGLSLFunc.h.
#ifndef LIGHT_GRID_H_
#define LIGHT_GRID_H_

#if LIGHT_GRID_ENABLED

#define LIGHT_GRID_SLOTS       LIGHT_GRID_CELL_SIZE
#define LIGHT_GRID_RES         LIGHT_GRID_SIZE_X
#define LIGHT_GRID_PER_CASCADE (LIGHT_GRID_RES * LIGHT_GRID_RES * LIGHT_GRID_RES)
#define LIGHT_GRID_CASCADES    LIGHT_GRID_CASCADE_COUNT
#define LIGHT_GRID_CELL_BASE   LIGHT_GRID_CELL_WORLD_SIZE

// ---- cascade geometry (dude lgCascadeOrigin / lgPickCascade; snap = no swim) ----
float cascadeCellSize( const int c )
{
    return LIGHT_GRID_CELL_BASE * exp2( float( c ) );
}

vec3 cascadeOrigin( const int c )
{
    const float cs = cascadeCellSize( c );
    return floor( globalUniform.cameraPosition.xyz / cs ) * cs
           - cs * float( LIGHT_GRID_RES / 2 );
}

// Base record offset of the cell containing worldPos; -1 if outside every
// cascade. cascadeLevel is the smallest containing cascade (0 = finest).
int lightGridCellBase( const vec3 worldPos, out int cascadeLevel )
{
    cascadeLevel = -1;
    for( int c = 0; c < LIGHT_GRID_CASCADES; c++ )
    {
        const float cs = cascadeCellSize( c );
        const vec3 rel = ( worldPos - cascadeOrigin( c ) ) / cs;
        if( all( greaterThanEqual( rel, vec3( 0.0 ) ) ) &&
            all( lessThan( rel, vec3( float( LIGHT_GRID_RES ) ) ) ) )
        {
            const ivec3 cell = ivec3( rel );
            const int linear = c * LIGHT_GRID_PER_CASCADE +
                ( cell.z * LIGHT_GRID_RES + cell.y ) * LIGHT_GRID_RES + cell.x;
            cascadeLevel = c;
            return linear * LIGHT_GRID_RECORDS_PER_CELL;
        }
    }
    return -1;
}

// World centre of a cell given its linear cell id (used by the fill compute).
vec3 lightGridCellCenter( const int cellLinear, out int cascadeLevel )
{
    cascadeLevel = cellLinear / LIGHT_GRID_PER_CASCADE;
    const int r = cellLinear - cascadeLevel * LIGHT_GRID_PER_CASCADE;
    const ivec3 cell = ivec3( r % LIGHT_GRID_RES,
                              ( r / LIGHT_GRID_RES ) % LIGHT_GRID_RES,
                              r / ( LIGHT_GRID_RES * LIGHT_GRID_RES ) );
    return cascadeOrigin( cascadeLevel ) +
           ( vec3( cell ) + 0.5 ) * cascadeCellSize( cascadeLevel );
}

float lightGridCellHalfDiag( const int cascadeLevel )
{
    return 0.8660254 * cascadeCellSize( cascadeLevel );
}

// ---- per-cell record pack/unpack (ShLightInCell = 16 B, reused verbatim) ----
// Record 0 = header: selected_lightIndex = count (bit 31 = overflow flag),
//                    selected_targetPdf  = sumImp (consume info / debug).
// Records 1..n     = slots: selected_lightIndex = light index,
//                           selected_targetPdf  = importance.
ShLightInCell makeGridHeader( const uint count, const float sumImp )
{
    ShLightInCell s;
    s.selected_lightIndex = count;
    s.selected_targetPdf  = sumImp;
    s.weightSum           = 0.0;
    return s;
}

ShLightInCell makeGridSlot( const uint lightIndex, const float imp )
{
    ShLightInCell s;
    s.selected_lightIndex = lightIndex;
    s.selected_targetPdf  = imp;
    s.weightSum           = 0.0;
    return s;
}

uint  gridCount( const ShLightInCell s )    { return s.selected_lightIndex & 0x7FFFFFFFu; }
bool  gridOverflow( const ShLightInCell s ) { return ( s.selected_lightIndex & 0x80000000u ) != 0u; }
float gridSumImp( const ShLightInCell s )   { return s.selected_targetPdf; }
uint  gridSlotLight( const ShLightInCell s ){ return s.selected_lightIndex; }
float gridSlotImp( const ShLightInCell s )  { return s.selected_targetPdf; }

#endif // LIGHT_GRID_ENABLED
#endif // LIGHT_GRID_H_
