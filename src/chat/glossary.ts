// Plain-language reference for the gene chat's system prompt: what each gene does on screen
// (INTRO always sent, ENTRIES keyed per gene kind and sent only for kinds present in the
// current preset), everyday words mapped to gene edits (LEXICON) and value-choosing rules (RULES).

/** Always sent: what a preset is made of, the section notes that apply to every preset (chain
 * stages, carrier params, colour and tone params, feel, reaction signals), kept short. */
export const INTRO = `
BODIES (1-3): each has shape, place, motion, deform, material, emit, feel, color(mapping), optional fuse.
Fields and flame ignore copy count.
At most one each of flame, solid and scene per preset.

CHAIN (up to 6 scene ops + 3 draw-space ops/body from the same kinds): warp-stage feeds back frame-to-frame(trails/streaming); view-stage just reshapes the
picture(no accumulation). Motion ops(zoom,rotate,translate,swirl,twist,ripple,noise,push,quad) are
warp-only; folds(mirror,tile,polar,kaleido,stretch,tunnel,mosaic,inversion)+v_ flame variations can run in either stage.

CARRIER(always present): halfLife=trail length(s to fade to half). floor=black-level cut/frame
(higher=trails vanish faster). blur=softens image. sharpen=edges sharpen/flats fade, grows
reaction-diffusion texture. border=coloured edge frame injected each frame, swells w/bass, carried
inward. Fluid carrier only: amount/vort/fnoise/fscale/famt=advection+vorticity/turbulence.
water(0=off)=beat drops spread ripples refracting the picture; wsize=drop radius.

PALETTE(3 hue slots around the song key, always present): hue=1st slot's offset from key;
spread=how far the slots spread; key=1 follows the song key..0 hue absolute.

COLOUR MAPPING(per body, common params): amount=how much the driver swings the hue; detail=how
much the shape's own shading(depth,bins,curve position) varies it.

MATERIAL: all have gain=brightness and blend=how it lands on the picture below(0 add,1 max,2
subtract,3 xor,4 screen,5 interlace); fill/textured/chrome hold steady brightness, line/glow/dots
accumulate into the trail.

TONE(whole-scene post, always present): sat=saturation; exposure=brightness; contrast; bloom=glow
bleed; adapt=eye-adapt speed; vignette=edge darkening; ca=chromatic aberration;
reflect/reflectY=mirror bottom of frame; tonemap=filmic or flame(log-density); relief=emboss the
picture as a lit surface(0 off); bump=surface height; light=light direction; gloss=shine;
metal=liquid-chrome palette reflections;
huemap=map brightness to cycling palette bands(0 off); bands=cycles; drift=scroll speed; poster=flat steps;
solar=solarize(bright folds back).
ACCENTS(built in, no gene needed): riff-note camera nudge, light+colour+hue per section, drop punch, drum
kick; tune/turn off via add_gene accent (hook/section/hue/frame/drop/kick, 0=off).

FEEL(per body, response curve+clock, always present): flow=levels follow music continuously;
step=sampled+held on clock grid(staccato). atk/rel=rise/fall time(s); thr=signal below ignored;
sens=sensitivity. div=clock unit in beats(0.5..16). lock: 1=locked to song grid(mechanical),
0=free-running(organic).

REACTIONS(signal->1 parameter+gain; up to 6; 1 reaction/parameter): drums/bass/vocals/other=
instrument level. hit=drum trigger. beat=pulse/beat. bar=slow wave/bar. complexity=mix busyness.
drop=structural drop. loud=overall loudness. melody=melody activity. build=tension pre-drop.
surge=beat envelope, cruises w/loudness, jumps on drops. barpulse=pulse/downbeat. section=pulse on
section change. tension=harmonic distance/dissonance. resolve=tonic resolution pulse, sized by released
tension. chordchange=pulse per chord change.
modulation=key-change pulse. swing=0 straight..1 triplet. push=backbeat offset from grid.
humanity=timing looseness. synco=offbeat accent density. bright=how bright the sound is. noisy=how noisy(breath,
distortion,cymbals). rough=how rough/buzzy/beating. attack=how sharp the onsets are(plucks, hits).
noteon=pulse at each melody note start. held=strength of the held melody note(0 between notes).
legato=0 staccato(short detached notes)..1 legato(held,tied,gliding). glide=how fast the pitch
slides. register=note height 0 low..1 high, holds last between notes(.5 if unavailable).
rising/falling=up/down pitch slides, 1 at 12 semitones/s, 0 between notes; no vibrato.
vibrato=vibrato depth. voice=how sung the melody sounds(0 steady synth lead..1 voice).
hook=pulse per note of the song's riff/hook(same each repeat). hookphase=0..1 through a repeat.
hookon=1 during one.
line=pulse per sung line. valence=words' mood 0 sad..1 happy. arousal=words' intensity(music's
mood without lyrics).
`;

/**
 * One entry per gene kind, keyed '<group>.<kind>'. group: a body locus (shape, place, motion, deform,
 * material, emit, color), 'op' (space-chain ops, including 'op.v_' for all flame variations as one entry),
 * 'carrier', 'palette', 'fuse' (one entry 'fuse.fuse') or 'gene' (an optional genome-wide gene, e.g. 'gene.choreo').
 * The text is what the kind looks like on screen plus its non-obvious params, as in the old GLOSSARY.
 */
export const ENTRIES: Record<string, string> = {
  // -------------------------------------------------------------- shape
  'shape.dot': 'disc.',
  'shape.polygon': 'n sides; round=corner round.',
  'shape.star': 'inner=inner radius, spikier when low.',
  'shape.segment': 'line stroke.',
  'shape.solid': 'solid(3D,1/preset): solid 0 tetra,1 cube,2 octa,3 icosa,4 polygon(sides),5 by section; tilt=3D tilt; inner=inner faces visible.',
  'shape.oracle': 'A blinking eye with a wheel of satellite eyes. Pupil dilates on beats, slit narrows it, gaze wanders and blink sweeps around the wheel. Eyes sets the count, orbit the distance. Crown lights filigree and rays follow the spectrum.',
  'shape.mirage': 'A melting sun over mountains and a mirrored sea. Melt makes the sun drip, eclipse moves a moon across it, shards and float control levitating crystals, tide sets the waterline and chop distorts the reflection.',
  'shape.leviathan': 'A 3D spine with paired metallic fins. Form selects wheel (0), serpent (1) or trefoil (2). Bones sets the joint count. Fold and twist articulate the fins. Surge sends a wave of light and movement along the spine on hits and note attacks.',
  'shape.planet': 'Ringed gas giant with a star field. Tilt opens the rings, reach extends their radius, opacity sets their shadows, light controls the crescent and storm disturbs the cloud bands. Spectrum lights concentric dust lanes, orbit adds glints and flare responds to beats.',
  'shape.medusa': 'Swimming luminous jellyfish. Dome and ribs shape the bell, pulse contracts it on beats, strands and length grow tentacles, curl and drift control their wake. Lace adds frills, spark lights the threads, mist adds plankton and depth lights the core.',
  'shape.arcade': 'Flight through neon gates. Form selects round (0), pointed (1) or square (2). Speed reverses below zero. Bend curves the path, spectrum lights the column meters and chase follows the beat. Wet and rough set the floor reflections.',
  'shape.ferrofluid': 'reflective 3D liquid surface with merging lobes and magnetic spires. form 0 pooled ink,1 floating droplets,2 twin lobes and a liquid bridge. blobs=count; spread=pole separation; tension=merging distance; spikes/frequency=spire height/density; magnet=drum/bass/note force; viscosity=motion lag; drift=pole wandering; turn/tilt=camera; sheen=reflections; iridescence=spectral colour.',
  'shape.origami': 'connected rigid folding panels: form 0 isometric Miura sheet,1 triangular concertina,2 hinged fan. Drum attacks fold the surface; sustained legato opens it smoothly. folds=crease count; rows=Miura rows; fold=resting closure; response=music articulation; stiffness=hinge return rate; curl=bias of strip/fan hinges; turn/tilt=camera; prism=colour separation; clarity=surface brightness.',
  'shape.fracture': 'solid glass shards with independent 3D positions, velocities and rotations. Drum hits give varied impulses; legato gathers the cloud. freedom=release from original slab (0 reassembles,1 free); drift=individual currents; pieces=cut resolution; form 0 rectangular cuts,1 oval cuts,2 diamond cuts; open=spread; impact=drum impulse; recovery=gather/return strength; thickness=solid depth; tumble=angular motion; turn/tilt=camera; prism=spectral edges; clarity=internal highlights.',
  'shape.lightning': 'fast shooting electrical arcs with recursively splitting branches. Gated drum hits launch the main bolt; melody onsets launch pitch-class-coloured strikes; bass, vocal and other onsets fire independent channels. size=scale; channels=2..6 independent lanes; branches=recursive splitting density; jagged=fractal displacement; speed=strike-front speed; decay=afterglow seconds; width=core thickness; spread=fan-out; fan=0 horizontal lanes to 1 crossing directions. No free-running strikes during silence.',
  'shape.ribbon': 'projection=mix of a live preset snapshot on the mesh; the Genes surface picker captures a whole preset or one body. shape.display={name,genome} holds the portable source (nested displays removed); path and source can breed separately. a rasterized 3D ribbon mesh driven by a damped spring chain. The shape.path array holds 2..64 editable {x,y,z,width,twist} control points: xyz=-2..2, width=0.1..2, twist=-12..12 turns. Arbitrary Catmull–Rom paths support knots, coils, loops and wavelets. size=whole shape scale; width=strip width; wind=music force; stiffness=restoring force; twist=turns along the strip; flow=travelling neon; turn=camera rotation; tilt=camera elevation; closed=join ends; speed=simulation speed. ink=glossy black interior; edges=twin neon rails; ripples=musical droplet splashes that spread across the surface. Defaults are 0, preserving earlier ribbons. No fixed shape modes.',
  'shape.lily': 'a luminous flower with individually curled, shaded petals, stamens and scrolling stems. size=bloom scale; petals=4..7; open=flower opening; curl=returning petal tips; veins=surface detail; stem=stem length(0 hides stems); shimmer=travelling colour. Use fill and high colour detail for rainbow petals, vocals to open, melody to curl.',
  'shape.plume': 'a shaded feather blade with curved shaft and fine barbs. size=half length; width=relative vane width; bend=signed curvature; taper=tip narrowing; barbs=ridge count; split=edge separation; sheen=highlight and colour shift. Works with materials, placements, deformation and fusion.',
  'shape.shell': 'shell(a ribbed logarithmic coil with a rounded surface): size=outer radius; turns=winding count; growth=radial expansion per radian; width=tube thickness; ribs=ridges per turn; relief=ridge shading; aperture=flared outer opening. Fill shows pearlescent shading; line traces the coil. Can be repeated or fused.',
  'shape.linkage': 'linkage(an articulated chain of limbs): size=scale; joints=2..8 links; width=bone thickness; curl=resting angle added at each joint; flex=amplitude of a bar-locked wave through the joints; taper=successive limb length and width; knuckle=joint bulb size. Each limb inherits its parent angle. Ring placement makes a many-armed mechanism.',
  'shape.fabric': 'fabric(a finite draped and pleated sheet): size=scale; aspect=width; folds=pleat count; depth=fold shading and scalloped edges; drape=sag; weave=antialiased threads; flutter=bar-locked rippling. Fill or chrome shows the fold lighting; line shows the moving hem. Can be repeated or fused.',
  'shape.branch': 'branch(a living branching tree, coral or antlers): size=scale; width=limb thickness; spread=fork angle in radians; ratio=child limb length; levels=2..6 generations; grow=reveal successive generations, useful with build or held notes; bend=slow bar-locked branch flex. Works with every material, placement and fusion.',
  'shape.compound': 'compound(one figure from up to 10 primitive parts blended into one distance field, e.g. a tower, a crescent moon, a village): size=scale (parts are in units of it). Each part: prim 0 ellipse,1 capsule(m=taper: top radius sx*(1-m), 1=cone/flame),2 box(m=corner round),3 triangle(m=apex shift, 1=wedge); op 0 union,1 smooth union(k),2 subtract,3 intersect(first part is the base); x/y=offset; sx/sy=size; rot=own turn; hue=palette offset of the part; bright=brightness weight(0 dark silhouette).',
  'shape.bars': 'mode 0 baseline,1 arc,2 ring,3 mirrored; fill=duty cycle.',
  'shape.curve': 'form 0 wave,1 circle,2 spiral,3 lissajous,4 arc,5 harmonograph; turns=spiral wraps; ra/rb=lissajous ratio.',
  'shape.plasma': 'plasma(field): warp=distortion; bands=colour bands; lines=line vs smooth; tempo/pulse/melHue=music-driven colour shift.',
  'shape.aurora': 'fall=ray falloff; wav=waviness.',
  'shape.terrain': 'terrain(hills over a valley): peaks=peak height; terrain=ridge shape; flash=downbeat flash.',
  'shape.edge': 'edge(edge strip): mode 0 skyline,1 melody,2 rain,3 ridge; side 0 right,1 top,2 bottom,3 left.',
  'shape.flame': 'flame(particle cloud,1/preset): rounds=iterations; flow=variation morph cycles/8 bars; breathe=zoom pulse per bass.',
  'shape.superscope': 'superscope(3D point curve): family 0 torus knot,1 sphere spiral,2 rose,3 coiled ring,4 lissajous,5 ring tunnel; p/q=frequencies; audio=wave/spectrum(spec) push; spinX/spinY=tumble turns/bar; persp=depth; n=points.',
  'shape.beams': 'beams(concert light shafts through haze, rig at the placement): count=heads; spread=truss length; fan=aim spread; sweep=swing size; pattern 0 unison,1 scissor,2 chase wave,3 alternate,4 step; period=bars per sweep; width=beam cone; haze=smoke density; gobo 0 open,1 breakup,2 ring,3 textured; hues=colour step per head; length=reach; flare=lens glow; accent=chase brightness; trig 0 clock,1 drum hits step the aims+riff notes chase,2 riff notes step the aims+hits chase.',
  'shape.scene': 'scene(ray-marched 3D,1/preset): scene 0 melting shapes,1 endless lattice(gap=corridor,spec=cells rise w/spectrum),2 ribbed tunnel(gap=bend,spec=ribs close in),3 mandelbox,4 mandelbulb,5 menger(iter=detail+cost; fscale/fold=box fold scale/limit; power=bulb power); cam 0 orbit,1 fly(dives into fractals),2 dolly zoom; roam=camera travel; res=render res; size; blend=melt; pulse=bass swell; kick=drum jolt; vary=section reshuffle; rim/ao/fog/glow=light.',
  'shape.cymatics': 'cymatics(Chladni sand plate, 1 copy): plate 0 square,1 round; size; modes=max mode number; source 0 chords,1 spectrum bands,2 section; hold=bars per figure; settle=beats to re-form; sand=grains vs lines; line=width; shake=bass jitter; rim=plate edge.',
  'shape.tonnetz': 'tonnetz(the harmony drawn as a tonal lattice, 1 copy): fifths run right, major thirds up-right, each small triangle is a chord(up=major,down=minor); note nodes glow with the notes sounding; the current chord triangle lights, the last chords leave a glowing path. scale=lattice step; follow=camera follows the walk(0=fixed on home); tilt=rotation(turns); nodes/lines/fill/echo(same chord elsewhere)/trail=brightness of each part; pulse=flash on chord change and resolution.',
  'shape.notes': 'notes(the melody drawn as it is played, 1 copy): time runs along a lane or round a ring, pitch across; held/gliding notes are a ribbon bending with the pitch (vibrato shimmers), each note start stamps a mark that fades when the note ends; legato music favours the ribbon, staccato the marks. mode 0 lane,1 ring; span=seconds shown; len=lane length/ring size; height=pitch range; now=where the present sits; tilt=rotation(turns); ribbon/thick=held-note brightness/width; marks=note-start marks; form 0 dot,1 spark,2 bar as long as the note,3 ripple; size; fade=seconds a mark fades after its note ends; rise=marks drift as they age; shimmer=vibrato sparkle; hues=hue spread over pitch; glow=halo.',
  'shape.cells': 'cells(Voronoi cell foam): mode 0 foam,1 veins,2 domes; warp=bent walls; fill=cell light; var=hue spread; pulse=beat pop.',
  'shape.landscape': 'landscape(the song as terrain the camera travels, 1/preset; knows the song ahead): altitude=energy, each drop a climb to a mountain pass with a sun over it, breakdowns=valleys, repeated sections reuse terrain; path 0 road,1 river,2 flight,3 rail; ground 0 hills,1 crystal,2 dunes,3 city blocks,4 ribbons; mark(landmark at each section start) 0 obelisks,1 gates,2 rings,3 beacons; look=seconds of song visible ahead; height=camera height; relief=energy->altitude; rough=terrain detail; wind=path meander; fog=horizon haze; glow=path lights+landmarks+drop sun; tint=key/mode tints the ground; kick=drum camera bump; rim=ridge light; res=render res(cost).',

  // -------------------------------------------------------------- place
  'place.point': 'fixed spot. Every placement: angle=static turn of the shape (turns; 0.25 stands a segment upright; turns a fold whole).',
  'place.orbit': 'copies circle a centre; follow=centre wander; rate=turns/bar; fuse=copies melt together.',
  'place.walker': '1-2 roaming heads; step=move/beat; every=beats/turn; square=90-deg turns.',
  'place.stations': '1 copy/instrument; inst=how much they move; xs=sideways roam; jump=snap on hit; swap=slots swap.',
  'place.row': 'copies along the bottom.',
  'place.float': 'copies drift on slow Lissajous paths; spread=area size.',
  'place.outline': 'copies travel a path; path 0 circle,1 polygon,2 figure-8.',
  'place.grid': 'grid(lattice fold, not real copies): lattice 0 square,1 hex,2 triangle; density=fraction lit; links=lines to lit neighbours; lock=turns/bar.',
  'place.ring': 'n copies on a ring.',
  'place.mirror': 'mirrors 1 copy across axis 0 vert,1 horiz,2 both.',

  // ------------------------------------------------------------- motion
  'motion.none': 'static.',
  'motion.spin': 'rate=turns/bar; alt=reverse alt bars; solids spin in 3D.',
  'motion.sway': 'side swing, period=bars.',
  'motion.bob': 'drifts/bar, bobs on beat.',
  'motion.drift': 'constant slow velocity, wraps at edges.',
  'motion.circle': 'small loop, period=bars.',
  'motion.hits': 'jolts/turns on drum hits.',
  'motion.weave': 'figure-eight flight around each resting position, locked to musical bars. radius=horizontal excursion; height=vertical excursion; period=bars/loop; angle=rotate the path in turns; stagger=phase gap per copy in turns; bank=periodic tilt in radians; counter=1 reverses odd copies. Bass can widen the loop; swing can open its height.',
  'motion.recoil': 'an onset kicks a damped spring, then the body overshoots and settles. source 0 drums,1 melody note starts,2 bass onsets,3 vocal onsets,4 other onsets; distance=travel; direction=travel angle in turns; tilt=turn in radians; frequency=oscillations/second; damping=settling strength(1 no overshoot); fan=spread of directions across copies.',
  'motion.pulse': 'size kick on beat.',

  // ------------------------------------------------------------- deform
  'deform.none': 'no deform.',
  'deform.arms': 'tapered curling arms reaching per instrument+loudness; curl=amount; turn=bars/direction change.',
  'deform.wobble': 'wobbling outline lobes; rate=turns/bar, swells w/bass.',
  'deform.noise': 'organic outline jitter.',
  'deform.ripple': 'Concentric waves twist bodies and curves around a movable center (x,y). Amp sets rotation, span sets wavelength, decay damps the outer waves and rate sets cycles per bar. Negative rates travel inward.',
  'deform.undulate': 'travelling sine bend shared by bodies and curves. amp=sideways travel; span=wavelength in scene units; rate=cycles/bar (negative reverses); angle=wave axis in turns; pin=keep the local centre fixed at 1, drift with the wave at 0. React amp to vocal/held, span to register for musical phrasing.',
  'deform.twist': 'rotation grows w/distance from centre, breathes w/loudness.',

  // ------------------------------------------------------------ material
  'material.line': 'glow outline; width(px); halo=glow spread. Every material: rings=concentric ring halos round the shape(0 none), rgap=ring spacing, rfade=each ring vs the one inside.',
  'material.fill': 'soft=edge softness; outline=cell outline; core=inner gradient; clip=hide below height.',
  'material.glow': 'soft blob, grows w/level; base=brightness at silence.',
  'material.dots': 'stippled fill.',
  'material.textured': 'tex 0 craters,1 stripes(sunset),2 windows.',
  'material.iridescent': 'saturated spectral surface with shaded folds and bright rims; prism=full colour-wheel shading vs the palette; sheen=white highlights; sat=colour saturation; rim=edge light. Reads the shape surface detail, especially lily/plume/fabric.',
  'material.chrome': 'mirror-like; chrome 0 plastic..1 mirror.',

  // --------------------------------------------------------------- emit
  'emit.lightning': 'fractal electrical emission from moving host bodies, independently breedable with every shape. Drum hits, pitch-coloured note starts and stem onsets fire separate channels. reach=bolt length; gain=bolt brightness; branches/jagged/speed/decay/width/spread/fan control arcs; sustain holds the latest melodic arc during legato, while staccato notes fire separate short strikes.',
  'emit.none': 'no trail.',
  'emit.trail': 'leaves light in feedback; tip=extra bright point at current position.',
  'emit.cover': 'paints over old trail instead of adding light; amt=opacity.',
  'emit.dye': 'pushes into fluid carrier on hits/beats.',
  'emit.sparks': 'sparks(1/preset): curl=swirliness; zoomFlow=inherits carrier zoom; life=lifetime; surge=extra burst; top=above/below body; body=source shape visibility.',
  'emit.slime': 'slime(1/preset): physarum agents grow glowing vein networks; count=agents; sa/sd=sensor angle/distance(sd=cell size); steer=steering; step=speed; deposit=trail laid; decay=trail kept/frame; diffuse=blur; body=source shape visibility; feed=the shape seeds veins; birth=agents reborn at the shape; onDrop 0 none,1 scatter,2 burst from the shape.',
  'emit.flock': 'flock(1/preset): boids circling the body; speed; radius=neighbourhood; align/cohere/separate=flocking rules; wander; home=pull to body; size=bird px; onDrop 0 none,1 burst outward,2 restart at body.',
  'emit.ecosystem': 'ecosystem(1/preset): instrument species of agents share a growth field; drums=predators chase plankton+dart on hits, bass=grazers eat flora+leave trails, vocals=pollinators bloom flora, other=plankton drift+get eaten; a species grows while its stem plays, starves when silent; count=agents; wD/wB/wV/wO=roster shares; glyph 0 creatures,1 points,2 comets,3 sigils; size; trail=streak length; predation/bloom/graze=interaction strengths; growth/starve=population rates; decay=flora kept/frame; speed; field=flora visibility; hues=species-palette rotation; body=source shape visibility.',

  // -------------------------------------------------------------- color
  'color.fixed': '1 hue.',
  'color.instrument': 'each copy=its instrument slot.',
  'color.pitch': 'chroma around the key.',
  'color.melody': 'follows the melody line.',
  'color.height': 'driven by vertical position.',
  'color.age': 'hue drifts w/time; rate=palette turns/bar.',
  'color.speed': "faster copies=more hue shift.",

  // ---------------------------------------------------------------- op
  'op.zoom': 'rate>0 flies outward,<0 inward.',
  'op.rotate': 'lock=bar-locked turns/bar; rate=free spin.',
  'op.translate': 'push; lanes=columns alternating 1x/2x speed.',
  'op.swirl': 'rotates near cx,cy; amt=strength+dir; k=falloff.',
  'op.twist': 'like swirl but grows w/distance.',
  'op.ripple': 'concentric/radial waves.',
  'op.noise': 'organic warble.',
  'op.push': 'shift along axis(x,y,radial).',
  'op.quad': 'z^2 warp, Julia-set-like coastlines.',
  'op.mirror': 'mirror(fold): reflects across axis.',
  'op.tile': 'tile(fold): repeats in a grid; n=cells/unit.',
  'op.polar': 'polar(fold): polar-coord map, radial symmetry.',
  'op.kaleido': 'kaleido(fold): n-fold mirror.',
  'op.inversion': 'Recursive circles of glass lenses. Use view to repeat the whole scene and light the rims, warp to fold its trails. N counts lenses, zoom sets the field of view, lens curves the glass, spin turns the wheel and pulse swells it on beats.',
  'op.mosaic': 'mosaic(fold): the picture in blocks; size=cell size; shape 0 square tiles,1 round LEDs,2 hexagons; gap=dark grout(view stage); angle/lock=grid turn; pulse=cells swell with bass.',
  'op.tunnel': 'tunnel(fold): the picture wrapped on a tunnel wall flown through; depth=tunnel size; speed=flight(neg=backward); twist=spiral; sides 0 round/3-8 polygon; rep=repeats round the wall; fog=dark far end.',
  'op.stretch': 'spectrum stretch; beat=extra pull on beat.',
  'op.v_': 'v_<name>(flame variation): bends space via that flame function; w=blend; s=scale.',

  // ----------------------------------------------------------- carrier
  'carrier.warp': 'feedback+chain: the existing picture warps and re-accumulates every frame(trails/streaming).',
  'carrier.fluid': 'velocity-advected: light is carried through a simulated fluid field.',
  'carrier.flow': 'flow-field: light drifts along a fixed flow field(no fluid sim).',
  'carrier.none': 'no persistence: each frame is redrawn fresh.',

  // ----------------------------------------------------------- palette
  'palette.analogous': '3 hue slots close together.',
  'palette.complementary': '3 hue slots, 2nd opposite the key.',
  'palette.triad': '3 hue slots evenly spaced.',
  'palette.split': '3 hue slots: the key\'s complement plus its neighbours.',
  'palette.mono': '3 hue slots near 1 hue.',
  'palette.free': "3 independently placed hue slots; hue=1st slot's offset, s1/s2=other slots' offsets from the first.",

  // ------------------------------------------------------------- fuse
  'fuse.fuse': 'FUSE(2nd shape merged in): mode 0 union(k=blend radius, grows w/bass),1 morph(t=mix),2 region(lit inside/along other shape). drive=what moves t(none,sweep,bass,melody,loud,surge).',

  // ------------------------------------------------------------- gene
  'gene.choreo': "CHOREO(optional, knows the song ahead): before drops the camera pushes in and leans, colour drains, light dims; slams on the drop, settles. lead=bars of build-up; curve=how late it bites; push=zoom-in; roll=lean(turns); drain=desaturate; dim=darken; punch=drop slam; relax=bars to settle. Each section type gets its own framing; frame=how far framings push/pan/lean; shot=which set of framings; glide=bars into new framing(0=cut); dolly=slow push-in across each section; scene=hue shift per section type. arc=zoom swell per phrase(phrase=bars).",
  'gene.harmony': 'HARMONY(optional, same chord same shape): each chord gets a fixed deformation from its place in the key, home chord=clean symmetric picture; on a chord change the picture glides to that chord\'s shape and holds it still for the chord, so repeating progressions repeat shapes. brk=how far mirror/tile/polar/kaleido folds slide out of register on chords far from home; warp=lopsided whole-frame warp on far chords, style 0 lean,1 off-centre swirl,2 buckle; settle=glide time(0.15~0.27s..1.2~0.4s); snap=light lift arriving home; kick=light lift per chord change. walk=palette hue shift as chords move from home; modHue=hue turn per fifth on key change; modTurn=world roll per fifth(turns); calm=home mutes colour, far chords saturate.',
  'gene.timbre': 'TIMBRE(optional): the sound\'s timbre becomes the bodies\' material. src=whose timbre(0 mix,1 drums,2 bass,3 vocals,4 other); bright sound=metallic sheen+highlight(sheen); pure tones=clear glass with a glowing rim(glass); noisy/distorted=sparkling grit(grain; scale=grain size); breathy=soft velvet bloom(velvet); sharp attacks flash outlines(edge); emboss=whole picture lit as a surface by roughness(glossy/metallic when bright).',
  'gene.groove': 'GROOVE(optional): motion takes the music\'s timing feel. Swung music: spins/sways/pulses land late on the off-beat(swing=share of the measured swing, sub 8|16=which pairs); sway=sideways lilt over 2 beats; off=pulse on the swung off-beat; lean=laid-back/pushed backbeat drags/leads motion; quantized music ticks(crisp=hold-then-snap, tick=ticks/beat); human timing: jitter=nudges on each hit; accent=kicks on syncopated hits.',
  'gene.drift': 'DRIFT(optional, performance layer): the preset travels through gene space over the song, each section a small mutation of the last; step=how far per section; morph=bars to morph(0=cut); kinds 0 params only,1 shapes change on drops,2 any section; what 0 all,1 form,2 colour,3 motion; ret=returning section type goes back to its earlier look; bound=max distance from the saved preset; seed=which journey. The saved preset stays the home.',
  'gene.dejavu': 'DEJAVU(optional, knows which sections repeat): a returning section (2nd chorus, riff) recalls its first appearance. recall=how strongly the remembered picture folds back in; blend=bars it takes; snap=where in the first appearance it is remembered; frame=camera returns to the remembered framing; hue=colours return; motion=spins/drifts rewind; evolve=each return more turned/pushed/hue-shifted; keep 1=re-remember every appearance; res=memory sharpness; cap=scenes held; min=how alike a return must be.',
  'gene.lyrics': 'LYRICS(optional, reads the sung words; no effect without lyrics): imagery words steer the picture, temporarily. pal=1 hue leans to the words (fire warm, water/cold blue, love pink, nature green, night deep blue, space violet, gold amber); tone=1 night/dark dim, light/gold brighten, happy lines vivid, sad pale; motion=1 rise/sky pull back+lift, fall sinks, speed/intense lines faster, dream/calm slower, storm shakes; chain=1 swells existing ripple/noise/swirl ops and water. strength=how far; lag=seconds to follow; kick=camera kick per new line; show 0 off,1 subtle caption,2 karaoke(next line too); smear=caption drawn into the feedback so the visual smears it.',
};

export const LEXICON = `
calmer/chill: carrier.halfLife up; op/motion/place rates ->0; material gain x0.7; reactions gain x0.6.
busier: add body/chain op if under caps; place count up; reactions gain up.
faster: op/motion/place rates x1.5-2; feel atk/rel down.
slower: op/motion rates x0.5-0.7; feel atk/rel up.
brighter: tone.exposure x1.15-1.3; material gain up.
darker/dimmer: tone.exposure x0.75-0.85; material gain down.
too dark: tone.exposure+material gain up.
too bright: tone.exposure down; tone.bloom down.
washed out/faded: tone.sat up; tone.contrast up; tone.exposure down a little; tone.bloom down.
more colourful: palette.spread up; tone.sat up; color mapping->instrument/pitch.
less colourful/muted: tone.sat x0.6-0.8; palette.spread down; palette->mono.
warmer: palette.hue "orange" (or "red", "amber").
colder: palette.hue "blue" (or "cyan", "teal").
bigger: shape r/size/radius x1.3-1.5; place spread/radius up.
smaller: shape r/size/radius x0.6-0.75.
sharper/crisper: material width down; carrier.sharpen up; tone.contrast up.
softer/blurrier: carrier.blur up; material width/glow up.
dreamy: carrier.halfLife+blur up; tone.bloom up; feel atk/rel up.
underwater: palette.hue "teal"; add_op ripple (warp); kind carrier fluid; carrier.blur up.
fire: palette.hue "orange"; material=glow/textured tex=1; emit=trail/sparks; tone.exposure up.
space/stars: add_body shape dot place grid (a star field) or emit sparks; add_op zoom with rate>0 (flying through space); palette.hue "blue".
psychedelic/trippy: chain ops up(kaleido,swirl,quad); palette=triad/split high spread; tone.ca up; deform=noise/wobble.
minimal/clean: 1 body; chain ops 0-1; deform=none; reactions 1-2.
aggressive/harder: feel atk down; reactions gain up; motion=hits/pulse; tone.contrast up.
punchier/on the beat: feel.lock=1; feel div=beat/bar; motion=pulse/hits; reaction src=beat/hit fast atk.
react to bass: reaction src=bass ->material gain, shape size, or motion amp.
react to vocals: reaction src=vocals ->color mapping amount or place wander.
build-up to the drop/cinematic: add choreo; push/drain/punch up; lead=bars of tension.
lyrics/words/karaoke: add lyrics; show=2 karaoke; smear=words melt in.
on the drop: reaction src=drop/surge ->tone.exposure or carrier.halfLife, fast atk.
calmer camera: accent.hook 0.
longer trails: carrier.halfLife x1.5-3.
shorter trails: carrier.halfLife x0.3-0.5.
no trails: kind bN.emit none, or kind carrier none.
fill more of the screen: place count up; spread/radius up; shape size up.
emptier/less cluttered: place count (walker: heads) down; remove_body a second body; shorter trails (carrier.halfLife down); shape size down.
more symmetry/kaleidoscope: add fold ops mirror/kaleido/polar, or place=grid/ring/mirror.
less symmetry: remove fold ops; place=point/walker/float.
spin/rotate: motion=spin rate up; or add chain op rotate.
stop spinning: motion=none or spin rate 0; zero rotate/swirl/twist ops.
more particles/sparks: emit=sparks; sparks count x1.5-2.
glow: material=glow; width/halo up; tone.bloom up.
neon: material=glow/line; tone.sat high; tone.bloom up; palette=triad/split high spread.
retro/oscilloscope: shape=curve form=0(wave)/1(circle); material=line; emit=trail.
smoother motion: bN.feel.atk x3 and bN.feel.rel x3 (slower response); bN.feel.lock 0; rates a little down.
jerkier/staccato: feel=step; feel.lock=1; motion=hits; feel atk down.
more depth: material=chrome/textured; tone.reflect on; carrier.sharpen up.
`;

export const RULES = `
Stay inside each parameter's min/max range from the glossary.
"A bit"/"slightly": ~20-30% change(x1.2-1.3 or x0.7-0.8). "Much"/"a lot": ~2x, or near the range's end.
Prefer adjusting existing parameters over switching a gene's kind, unless the request names a new look(e.g. "switch to fire").
Caps: max 3 bodies/genome, 6 reactions, 6 chain ops, 3 deform ops/body.
1 reaction per parameter at a time; retarget or remove the old one before adding to the same target.
Only 1 flame + 1 solid + 1 scene shape per preset. Field shapes(plasma,aurora,terrain,edge,scene)+flame always draw 1 copy regardless of place count.
GPU budget ~8ms/frame; costliest: sparks count, flame count, place copy count, body count. Raise cautiously; lower another cost when adding one.
When unsure which gene a word means, prefer the most direct parameter(e.g. "brighter"=tone.exposure before material gain) and say what changed.
`;
