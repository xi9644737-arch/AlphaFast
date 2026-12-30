# Physical observation contract

The 480-position multimode candidate has one external acquisition path.
An action chooses whether to acquire, deliberate using existing brain state,
or finish acquisition; if acquiring it chooses physical center, extent,
resolution and dwell. Previously observed positions remain valid. Sequential
location is a neutral cursor prior rather than a second path. No minimum
coverage is enforced. The finite episode budget is a resource ceiling, not
a required reading length.

`PhysicalObservationPacket` is the acquisition boundary. The controller receives
physical positions and lengths, not source values. A selected region yields
its measured ordered moments. Different resolutions quantize the measured
signal; fine singleton acquisition preserves the measured projection.
A dwell resamples the selected region and can change the angle between samples.
An observation phase is an actual orientation coordinate of the eye and evolves
from the eye-brain state and actual acquisition. The 48-entry physical
interface uses 24 plane projections, periodic in angle. This is an explicit
initial geometric choice, not a semantic partition. The eye amplitudes evolve
without global bounded normalization. Brain native relational constraints
remain distinct from the sensory amplitude representation.

The brain chooses expression over all currently transport-legal events, using
predicted consequences, including end. The external codec transports only the
chosen bytes; it does not shortlist semantic candidates.

Physical action feedback is determined after actual observation: future outcome
prediction error plus measurement cost, with action return and finite temporal
credit. Independent held-out acquisition results are recorded privately.
The source contains the experiment, not private data or weights.
