"""Native relation action refined by residual-field tangent, not an extra reasoning module."""

import math, torch
from dataclasses import dataclass
import torch.nn as nn
from shared_relation import SharedRelationAlpha
from alpha import (
    unit,
    mv,
    open_residual_flow,
    local_reorganize,
    innovation_residual,
    endpoint_open_generator,
    curvature_tangent_step,
    endpoint_boost_coordinate,
    generator_boost_coordinate,
    rational_open_flow,
    bounded_relation_endpoint,
)


@dataclass(frozen=True)
class ObservationState:
    """Transient eye state; not a second learning model or a copy of the brain."""
    index: int
    direction: torch.Tensor
    known: torch.Tensor
    remaining: torch.Tensor
    count: int = 0
    surprise: torch.Tensor | None = None


@dataclass(frozen=True)
class ObservedEvidence:
    index: int
    direction: torch.Tensor
    predicted: torch.Tensor
    actual: torch.Tensor
    innovation: torch.Tensor
    effective: torch.Tensor


@dataclass(frozen=True)
class PhysicalObservation:
    mean: torch.Tensor
    ordered_moment: torch.Tensor
    position: torch.Tensor
    region: torch.Tensor
    sample_cost: torch.Tensor
    phase: torch.Tensor | None = None


class PhysicalObservationPacket:
    """External acquisition boundary: only chosen samples cross to the eye.

    The policy receives positions and valid lengths, never the packet contents.
    Quantization, range and sample cost describe the physical interface, not
    semantic importance. A new source can implement this same contract.
    """
    precision_steps=(.25,.0625,0.)
    precision_costs=(.25,.5,1.)

    def __init__(self,values,lengths):
        if values.ndim!=3 or lengths.shape!=(values.shape[0],):
            raise ValueError('expected B,N,C observations and B valid lengths')
        if values.shape[1]<1 or bool(((lengths<0)|(lengths>values.shape[1])).any()):
            raise ValueError('invalid packet extent')
        self._values=values
        self.lengths=lengths
        self.index=torch.arange(values.shape[1],device=values.device)[None,:].expand(values.shape[0],-1)
        self.valid=self.index<lengths[:,None]
        self.positions=2*self.index.to(values.dtype)/(lengths[:,None]-1).clamp_min(1)-1

    def acquire(self,center,radius,precision,active,phase=None):
        region=((self.index-center[:,None]).abs()<=radius[:,None])&self.valid&active[:,None]
        # Gather only chosen physical samples, then reduce by independent
        # packet. This is the same ordered moment, without per-sample CPU
        # synchronization. No unselected value is retrieved.
        row,col=region.nonzero(as_tuple=True)
        selected=self._values[row,col]
        if phase is not None:
            angles=phase.index_select(0,row)
            axis=torch.stack((angles.cos(),angles.sin()),-1)
            pairs=selected.reshape(len(selected),self._values.shape[-1]//2,2)
            selected=((pairs*axis).sum(-1,keepdim=True)*axis).flatten(1)
        step=self._values.new_tensor(self.precision_steps)[precision.index_select(0,row)][:,None]
        rounded=(selected/step.clamp_min(1e-12)).round()*step
        measured=torch.where(step>0,rounded+(selected-selected.detach()),selected)
        pos=self.positions.gather(1,center[:,None])
        relative=(self.positions[row,col]-pos[row,0])[:,None]
        denominator=region.sum(-1).to(self._values.dtype)
        zeros=self._values.new_zeros((len(center),self._values.shape[-1]))
        mean=zeros.index_add(0,row,measured)/denominator.clamp_min(1)[:,None]
        moment=zeros.index_add(0,row,measured*relative)/denominator.clamp_min(1)[:,None]
        cost=denominator*self._values.new_tensor(self.precision_costs)[precision]
        return PhysicalObservation(mean,moment,pos,region,cost,phase)



def action_exposure(amplitude, reference):
    a = torch.as_tensor(amplitude, dtype=reference.dtype, device=reference.device)
    if a.ndim == 0:
        a = a.expand(reference.shape[0])
    if a.shape != (reference.shape[0],):
        raise ValueError("one write amplitude per independent state")
    return a[:, None, None]


def scaled_boost(d, amplitude):
    """Scale the integrated generator, not its direction or prediction error."""
    n = d.norm(dim=-1, keepdim=True)
    alpha = action_exposure(amplitude, d)
    m = n.clamp_max(1 - torch.finfo(d.dtype).eps)
    factor = torch.where(n > 1e-7, torch.tanh(alpha * torch.atanh(m)) / n.clamp_min(1e-12), alpha)
    return d * factor


class EvidenceRelationAlpha(SharedRelationAlpha):
    def __init__(self, symbols=(), rel_m=20, normalization_reference_m=40, condition_rank=0, active_io=False):
        super().__init__(symbols)
        if rel_m < 1 or normalization_reference_m <= 0:
            raise ValueError("invalid relation dimensions")
        self.normalization_reference_m = normalization_reference_m
        if rel_m != self.rel_m:
            self.rel_m = rel_m
            self.m = self.n_relations * rel_m
            self.d = self.m * self.k
            self.state_scale.fill_(math.sqrt(self.d))
            self.sensor = nn.Linear(8 * 24, self.d, bias=False)
            self.read_norm = nn.LayerNorm(self.d)
            self.rec = nn.Linear(self.d, self.m + self.k)
            self.code = nn.Parameter(torch.zeros(self.vocab_size, self.d + self.m + self.k))
            self.visual_residual = nn.Parameter(
                torch.zeros(self.sensor.in_features, self.m + self.k)
            )
            self.action_delta = nn.Parameter(torch.zeros(self.m + self.k))
        # A(o) = A + V diag(tanh(U o)) H. Zero V preserves the parent law.
        self.condition_rank = condition_rank
        if condition_rank:
            self.condition_input = nn.Linear(self.m + self.k, condition_rank, bias=False)
            self.condition_state = nn.Linear(self.d, condition_rank, bias=False)
            self.condition_out = nn.Linear(condition_rank, self.m + self.k, bias=False)
            nn.init.zeros_(self.condition_out.weight)
        self.active_io = active_io
        if active_io:
            # The whole shared field supplies external prediction and physical
            # control decisions. These are readout coordinates, not assigned
            # internal fields or independently recurrent brains.
            a = self.m + self.k
            self.interface_readout = nn.Linear(self.d, a + 8)
            self.eye_feedback = nn.Linear(a + 4, 8, bias=False)
            self.address_effect = nn.Linear(2, a, bias=False)
            with torch.no_grad():
                self.interface_readout.weight[:a].zero_()
                self.interface_readout.bias[:a].zero_()
                self.eye_feedback.weight.zero_()
                self.address_effect.weight.zero_()
        self.evidence_step = nn.Parameter(torch.zeros(()))
        # Research homotopy from the deployed field to innovation-preserving flow.
        # No new learned parameter and no separate inference path.
        self.residual_transport_strength = 0.0
        self.endpoint_transport_mix = 0.0
        self.curvature_transport_mix = 0.0
        self.endpoint_innovation_mix = 0.0
        self.closed_exposure_mix = 0.0

    def interaction(self, h, o):
        x = h * self.state_scale
        z = self.rec(x) + o
        if self.condition_rank:
            z = z + self.condition_out(self.condition_input(o).tanh() * self.condition_state(x))
        return z

    def open_arguments(self, h, o, direct_endpoint=False, write_exposure=None):
        X = h.reshape(-1, self.n_relations, self.rel_m, self.k)
        z = self.interaction(h, o)
        # Preserve the radial normalization when an isometric row refinement
        # replicates the row coordinates but not the column direction.
        if self.m == self.normalization_reference_m:
            power = z.square().mean(-1, keepdim=True)
        else:
            ar0, br0 = z.split((self.m, self.k), -1)
            power = (
                ar0.square().sum(-1, keepdim=True) * (self.normalization_reference_m / self.m)
                + br0.square().sum(-1, keepdim=True)
            ) / (self.normalization_reference_m + self.k)
        z = z / (1 + power).sqrt()
        ar, br = torch.tanh(z).split((self.m, self.k), -1)
        ar = ar.reshape(-1, 2, self.rel_m)
        br = br[:, None, :].expand(-1, 2, -1)
        b = unit(br)
        target = ar / math.sqrt(self.rel_m)
        residual = target - mv(X, b)
        # Steepest tangent correction preconditioned by remaining open-ball geometry.
        # This is geometric freedom, not calibrated statistical uncertainty.
        grad = mv(X.transpose(-1, -2), residual)
        g = grad - (b * grad).sum(-1, keepdim=True) * b
        S = X.transpose(-1, -2) @ X
        v = g - mv(S, g)
        v = v - (b * v).sum(-1, keepdim=True) * b
        legacy = unit(b + self.evidence_step.tanh() * v)
        if self.curvature_transport_mix:
            safe = curvature_tangent_step(X, b, target, self.evidence_step.tanh())
            b = unit(legacy + self.curvature_transport_mix * (safe - legacy))
        else:
            b = legacy
        q = mv(X, b)
        residual = target - q
        if self.residual_transport_strength:
            residual = innovation_residual(q, residual, self.residual_transport_strength)
        rate = self.duration.tanh() * br.norm(dim=-1, keepdim=True) / math.sqrt(self.k)
        if write_exposure is not None:
            # New active interface: phase is the corrected unit vector b;
            # the exposure is independent of the magnitude of the phase logits.
            rate = write_exposure.expand_as(rate)
        if self.endpoint_transport_mix:
            # One scalar relation-change budget, not independent radial/tangent gains.
            # Current duration magnitude supplies a smooth bounded fraction away from zero.
            fraction = -torch.expm1(-rate.abs())
            # Keep the very same effective innovation in the finite endpoint
            # path. The legacy endpoint used target-q even after transforming
            # the residual, silently bypassing that transform at mix=1.
            displacement = fraction * (
                (target - q) + self.endpoint_innovation_mix * (residual - (target - q))
            )
            endpoint = (
                bounded_relation_endpoint(q, displacement)
                if self.endpoint_innovation_mix
                else q + displacement
            )
            valid = (q.square().sum(-1, keepdim=True) < 1 - 1e-5) & (
                endpoint.square().sum(-1, keepdim=True) < 1 - 1e-5
            )
            old = rate * residual
            if direct_endpoint and self.endpoint_transport_mix == 1.0:
                return (
                    X,
                    torch.where(
                        valid,
                        endpoint_boost_coordinate(q, endpoint),
                        generator_boost_coordinate(old),
                    ),
                    b,
                    torch.ones_like(rate),
                )
            gen = torch.where(valid, endpoint_open_generator(q, endpoint), old)
            residual = old + self.endpoint_transport_mix * (gen - old)
            rate = torch.ones_like(rate)
        return X, residual, b, rate

    def advance(self, h, o, e=None, *, amplitude=None):
        direct = self.endpoint_transport_mix == 1.0
        amount = None if amplitude is None else action_exposure(amplitude, h)
        independent = self.active_io and amount is not None
        X, r, b, rate = self.open_arguments(h, o, direct_endpoint=direct,
                                            write_exposure=amount if independent else None)
        if amount is not None and not independent:
            if direct:
                r = scaled_boost(r, amount[:, 0, 0])
            else:
                rate = rate * amount
        y = rational_open_flow(X, r, b) if direct else open_residual_flow(X, r, b, rate)
        if self.closed_exposure_mix:
            # Half-rapidity d supplies the actual finite action exposure.
            d = r if direct else generator_boost_coordinate(rate * r)
            mag = d.norm(dim=-1, keepdim=True)
            exposure = 1 + self.closed_exposure_mix * (2 * mag / (1 + mag.square()) - 1)
            if amount is not None:
                exposure = exposure * amount.clamp(0, 1)
            out = local_reorganize(y, exposure=exposure).flatten(1)
        elif amount is not None:
            out = local_reorganize(y, exposure=amount.clamp(0, 1).expand_as(rate)).flatten(1)
        else:
            return local_reorganize(y).flatten(1)
        # For a disabled external write, neither open nor closed dynamics run.
        # A distinct internal think action may still be requested independently.
        return out if amount is None else torch.where(amount[:, 0] == 0, h, out)

    def receive(self, ids):
        """Receive an entire ORDERED packet without changing the relation state.

        Each row remains separately addressable; no bag-of-words reduction.
        Encoding is not itself a native time step.
        """
        if ids.ndim != 2:
            raise ValueError("expected ordered batch of events")
        return self.direction(ids)

    def visual_packet(self, pixels):
        """Native effective visual entry, before any brain write or gaze gain."""
        if pixels.ndim == 2:
            pixels = pixels[:, None, :]
        if pixels.ndim != 3 or pixels.shape[-1] != self.sensor.in_features:
            raise ValueError("invalid ordered visual packet")
        return torch.nn.functional.linear(self.sensor(pixels), self.rec.weight) + pixels @ self.visual_residual

    def predict_observation(self, h):
        """Predict the next effective observation from the OLD state alone.

        The existing recurrent mapping is the initial predictor; its actual
        predictive quality is learned from later observations, not assumed.
        """
        if self.active_io:
            return self.interface_readout(self.read_norm(h*self.state_scale))[..., :self.m+self.k]
        return self.rec(h * self.state_scale)

    def physical_control(self, h, eye=None, *, packet_length=0, pending=False):
        """One shared field selects external/inner actions and continuous address/amplitude.

        Modes: directed look, full look, write, think, emit, finish. The
        interface only specifies physically available operations, not internal
        semantic roles. Choice parameters are trained on actual consequences.
        """
        if not self.active_io:
            raise ValueError("active control is not enabled")
        z = self.interface_readout(self.read_norm(h*self.state_scale))[..., self.m+self.k:]
        if eye is not None:
            coord = 2*eye.index/max(packet_length-1,1)-1
            info = 1-eye.remaining.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True)
            surprise = info.new_zeros(info.shape) if eye.surprise is None else eye.surprise
            side = torch.cat((eye.direction, info, info.new_full(info.shape,coord), surprise, info.new_full(info.shape,float(pending))), -1)
            z = z + self.eye_feedback(side)
        return z[..., :6], z[..., 6].sigmoid(), z[..., 7].sigmoid()

    def addressed_observation(self, effective, position, length):
        """Preserve source address alongside selected content; learned coupling."""
        if not self.active_io:
            return effective
        pos = effective.new_full((effective.shape[0],1),2*position/max(length-1,1)-1)
        size = effective.new_full(pos.shape, math.log1p(length))
        return effective + self.address_effect(torch.cat((pos,size),-1))

    def begin_observation(self, h, index=0, prior=None):
        a = self.m + self.k
        forecast = self.predict_observation(h)
        q = forecast if prior is None else prior.direction + forecast
        q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return ObservationState(index, q, h.new_zeros((h.shape[0], a)),
                                torch.eye(a, device=h.device, dtype=h.dtype).expand(h.shape[0], a, a).clone())

    def observe_direction(self, h, packet, eye, probe=None):
        """Read a novel projection, with no write into h. The forecast is formed
        before addressing the raw observation. Eye and brain remain separate.
        """
        if packet.ndim != 3 or packet.shape[0] != h.shape[0] or packet.shape[-1] != self.m + self.k:
            raise ValueError("invalid ordered observation packet")
        if not 0 <= eye.index < packet.shape[1]:
            raise ValueError("observation outside packet")
        forecast = self.predict_observation(h)
        # Brain and previous eye dynamics influence where to look. A new
        # direction is sought in the still-unobserved subspace, not a semantic slot.
        guess = eye.direction + forecast if probe is None else probe
        v = mv(eye.remaining, guess)
        n = v.norm(dim=-1, keepdim=True)
        diagonal = eye.remaining.diagonal(dim1=-2, dim2=-1)
        idx = diagonal.argmax(-1)
        fallback = eye.remaining.gather(-1, idx[:, None, None].expand(-1, self.m + self.k, 1)).squeeze(-1)
        v = torch.where(n > 1e-6, v, fallback)
        n = v.norm(dim=-1, keepdim=True)
        active = n > 1e-5
        q = torch.where(active, v/n.clamp_min(1e-12), torch.zeros_like(v))
        predicted = (forecast * q.detach()).sum(-1, keepdim=True)
        actual = (packet[:, eye.index] * q).sum(-1, keepdim=True)
        innovation = actual - predicted
        observed = actual * q
        remaining = eye.remaining - q.unsqueeze(-1) * q.unsqueeze(-2)
        remaining = (remaining + remaining.transpose(-1, -2)) * .5
        # Real evidence changes the eye estimate and future direction. The
        # subtraction comes from measuring a new orthonormal direction.
        known = eye.known + observed
        direction = unit(q - innovation * q + eye.direction)
        next_eye = ObservationState(eye.index, direction, known, remaining, eye.count + 1, innovation.abs())
        return next_eye, ObservedEvidence(eye.index, q, predicted, actual, innovation, observed)

    def observe_full(self, h, packet, eye):
        """A full-resolution observation when selective readings are not cheaper.
        The eye still does not write the brain. Order and exact source address
        remain available to the scheduler, including across multiple reads.
        """
        if not 0 <= eye.index < packet.shape[1]:
            raise ValueError("observation outside packet")
        predicted = self.predict_observation(h)
        actual = packet[:, eye.index]
        innovation = actual - predicted
        q = unit(eye.direction + predicted + actual)
        next_eye = ObservationState(eye.index, q, actual, torch.zeros_like(eye.remaining), self.m + self.k, innovation.norm(dim=-1,keepdim=True))
        return next_eye, ObservedEvidence(eye.index, q, predicted, actual, innovation, actual)

    def proposed_amplitude(self, h, eye, evidence):
        """Learnable through the shared field; amount and prediction error are distinct.

        The initial policy uses the alignment of the OLD state prediction with
        the eye's observation direction, not raw error or its magnitude. Task
        consequences can train these common parameters. No surprise reward.
        """
        if self.active_io:
            return self.physical_control(h,eye)[2]
        direction = unit(evidence.direction)
        prior = self.predict_observation(h)
        alignment = (unit(prior) * direction).sum(-1)
        return torch.sigmoid(alignment + self.duration)

    def observe_and_write(self, h, packet, eye, *, amplitude=None, selective=False):
        """A complete observation/write cycle without binding it to input arrival."""
        eye, evidence = (self.observe_direction(h, packet, eye) if selective
                         else self.observe_full(h, packet, eye))
        amount = self.proposed_amplitude(h, eye, evidence) if amplitude is None else amplitude
        return self.write_observation(h, evidence.effective, amount), eye, evidence, amount

    def write_observation(self, h, effective, amplitude):
        """Commit the observed effective direction at independently chosen strength."""
        return self.advance(h, effective, amplitude=amplitude)

    def think(self, h, amplitude=1.):
        """One independent native internal tick: no new external observation."""
        return self.advance(h, h.new_zeros((h.shape[0], self.m + self.k)), amplitude=amplitude)

    def future_loss(self, h, actual, ticks=0):
        """Forecast a real future effect and score it only after reveal."""
        _, forecast = self.forecast_future(h, ticks)
        if forecast.shape != actual.shape:
            raise ValueError("forecast and actual must refer to the same observation")
        return (forecast - actual.detach()).square().mean()

    def forecast_future(self, h, ticks):
        """Tentative future state produced without revealing future observations."""
        for _ in range(ticks):
            h = self.think(h)
        return h, self.predict_observation(h)

    def prediction_loss(self, evidence):
        """External forecast error, not internal open-flow projection residual."""
        # Only actual measured target participates; no fabricated reward and no
        # amplitude term that rewards deliberately increasing surprise.
        return (evidence.predicted - evidence.actual.detach()).square().mean()

    def consequence(self, h, ids):
        """Joint log probability of a supplied actual outcome and its native continuation.
        ids includes the terminal event if the outcome is complete. Only actual
        nonterminal actions advance the relation field. This is the model's
        conditional output law, not a calibrated posterior over latent hypotheses.
        """
        if ids.ndim != 2 or ids.shape[1] < 1:
            raise ValueError("expected batch and outcome sequence")
        if ids.shape[1] > 1 and (ids[:, :-1] == 0).any():
            raise ValueError("terminal must be last")
        if ids.shape[1] == 1:
            logits = self.read(h)[:, None, :]
            hnext = h
        else:
            z, hnext, _ = self.generated(ids[:, :-1], h)
            logits = torch.cat((self.read(h)[:, None, :], z), 1)
        logmass = logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        if (ids[:, -1] != 0).any():
            _, advanced, _ = self.generated(ids[:, -1:], hnext)
            hnext = torch.where((ids[:, -1] != 0).unsqueeze(-1), advanced, hnext)
        return logmass.sum(-1), hnext, logits

    def conditional_consequences(self, h, observations, outcomes):
        """Compare actual alternative consequences under current conditions.
        Temporary differentiable branches use the same field; no persistent
        hypothesis, fixed semantic label, or separately learned relation table.
        """
        states = [self(q, h, True)[1] for q in observations]
        matrix = torch.stack(
            [torch.stack([self.consequence(s, y)[0] for y in outcomes], -1) for s in states], -2
        )
        return matrix, states

    def advance_batch(self, ids, lengths, h, generated=False):
        """Padded execution of the SAME action law. Padding is not an event.
        Each row retains its terminal state; valid positions have ordinary derivatives.
        """
        if ids.ndim != 2 or lengths.ndim != 1 or ids.shape[0] != lengths.numel():
            raise ValueError("invalid ragged batch")
        if bool((lengths < 0).any()) or bool((lengths > ids.shape[1]).any()):
            raise ValueError("invalid lengths")
        o = self.direction(ids) + (self.action_delta if generated else 0)
        return self.advance_directions(o, lengths, h)

    def advance_directions(self, o, lengths, h, read=True):
        """One native recurrence for any effective observation direction.
        Ragged masks never introduce padding events. Skip unused readouts.
        """
        if (
            o.ndim != 3
            or o.shape[-1] != self.m + self.k
            or lengths.ndim != 1
            or lengths.numel() != o.shape[0]
        ):
            raise ValueError("invalid direction batch")
        if bool((lengths < 0).any()) or bool((lengths > o.shape[1]).any()):
            raise ValueError("invalid lengths")
        states = []
        for j in range(o.shape[1]):
            nxt = self.advance(h, o[:, j])
            h = torch.where((lengths > j).unsqueeze(-1), nxt, h)
            states.append(h)
        trace = torch.stack(states, 1) if states else h.new_empty((h.shape[0], 0, self.d))
        logits = self.read(trace) if read else None
        return logits, h, trace


class CoupledEyeBrainAlpha(EvidenceRelationAlpha):
    """One 480-scalar native field: eye 15x8; brain 20x8+20x8+5x8.

    The original brain pair retains its native alpha coordinates. The extra
    brain capacity and the eye are part of the same evolving state, not a
    separate model. Language has no persistent field allocation.
    """
    state_dim=480
    eye_dim=120
    brain_dim=360

    def __init__(self,symbols=(),condition_rank=0,normalization_reference_m=40,coupling_rank=16,gaze=True):
        super().__init__(symbols,rel_m=20,normalization_reference_m=normalization_reference_m,condition_rank=condition_rank)
        a=self.m+self.k
        # A nonsemantic orthonormal physical encoding, used only to initialize
        # a lossless coupling of the old effective observation with the eye.
        generator=torch.Generator().manual_seed(480120360)
        basis=torch.linalg.qr(torch.randn(120,a,generator=generator,dtype=torch.float64)).Q.float()
        self.register_buffer('eye_basis',basis)
        self.coupling_rank=coupling_rank
        self.gaze_enabled=True
        if coupling_rank:
            # Joint low-rank feedback: eye correction and transmission share
            # the same learned modes of the entire continuous field.
            self.feedback_in=nn.Linear(480,coupling_rank,bias=False)
            self.feedback_eye=nn.Linear(coupling_rank,120,bias=False)
            self.feedback_gate=nn.Linear(coupling_rank,a)
        else:
            self.eye_recurrence=nn.Linear(120,120,bias=False)
            self.brain_eye=nn.Linear(360,120,bias=False)
            self.transfer_control=nn.Linear(480,a)
        self.eye_output=nn.Linear(120,a,bias=False)
        self.extra_target=nn.Linear(480,13,bias=False)
        self.extra_transfer=nn.Linear(40,a,bias=False)
        self.extra_language=nn.Linear(40,self.vocab_size,bias=False)
        self.future_readout=nn.Linear(360,a)
        self.gaze_center=nn.Linear(coupling_rank if coupling_rank else 480,1)
        self.gaze_brain_mix=nn.Parameter(torch.tensor(-1.0986122887))
        self.position_effect=nn.Linear(2,a,bias=False)
        # Physical control, shared over every packet length and location.
        # Mode: look, deliberate without external data, finish observing.
        # Extent, precision and dwell are independent physical choices.
        self.observation_action=nn.Linear((coupling_rank or 480)+3,3+3+3+3)
        self.observation_moment=nn.Linear(a,a,bias=False)
        self.observation_phase_step=nn.Linear(coupling_rank or 480,a//2)
        self.observation_phase_feedback=nn.Linear(a,a//2,bias=False)
        with torch.no_grad():
            self.observation_action.weight.zero_()
            self.observation_action.bias.copy_(torch.tensor([1.,-2.,-2.,1.,0.,-1.,-1.,0.,1.,1.,-1.,-2.]))
            self.observation_moment.weight.copy_(torch.eye(a)*.25)
            self.observation_phase_step.weight.normal_(std=.02);self.observation_phase_step.bias.zero_()
            self.observation_phase_feedback.weight.normal_(std=.01)
        with torch.no_grad():
            if coupling_rank:
                self.feedback_in.weight.normal_(std=.02)
                self.feedback_eye.weight.normal_(std=.01)
                self.feedback_gate.weight.zero_();self.feedback_gate.bias.fill_(1.)
            else:
                self.eye_recurrence.weight.normal_(std=.001);self.brain_eye.weight.normal_(std=.001)
                self.transfer_control.weight.zero_();self.transfer_control.bias.fill_(1.)
            self.eye_output.weight.copy_(basis.T)
            self.extra_target.weight.normal_(std=.01);self.extra_transfer.weight.normal_(std=.001)
            self.extra_language.weight.zero_()
            self.future_readout.weight.zero_();self.future_readout.bias.zero_()
            self.gaze_center.weight.normal_(std=.001);self.gaze_center.bias.zero_()
            self.position_effect.weight.zero_()

    def tensorize(self,h,shape=(2,2,2),perturb=0.,seed=480):
        """Lift each of 480 real entries to an order-three tensor. No new
        interaction, weights, learned axis projection, or independent model.
        A symmetric lift is exactly the scalar model on each component.
        """
        if h.shape[-1]!=480 or len(shape)<2:raise ValueError('invalid state tensor shape')
        n=math.prod(shape)
        lift=h.unsqueeze(-1).expand(*h.shape,n).clone()
        if perturb:
            g=torch.Generator().manual_seed(seed)
            delta=torch.randn(lift.shape,generator=g,dtype=torch.float64).to(lift)
            delta=delta-delta.mean(-1,keepdim=True)
            lift=lift+perturb*delta
        return lift.reshape(*h.shape,*shape)

    def _tensor_components(self,h):
        shape=h.shape[2:];n=math.prod(shape)
        if h.shape[1]!=480 or not shape:raise ValueError('expected B,480,tensor axes')
        return h.reshape(h.shape[0],480,n).transpose(1,2).reshape(-1,480),shape,n

    def _from_components(self,h,b,shape,n):
        return h.reshape(b,n,480).transpose(1,2).reshape(b,480,*shape)

    def tensor_advance(self,h,o,amplitude=None):
        flat,shape,n=self._tensor_components(h);b=h.shape[0]
        if o.ndim==2:
            o=o[:,None,:].expand(b,n,o.shape[-1]).reshape(b*n,-1)
        else:
            o=o.reshape(b,o.shape[1],n).transpose(1,2).reshape(b*n,-1)
        if torch.is_tensor(amplitude) and amplitude.ndim:
            amplitude=amplitude[:,None].expand(b,n).reshape(-1)
        # A single batched evaluation of the same scalar native law in all
        # fibers. No interaction between tensor indices is introduced.
        next_state,gate=self.advance_with_gate(flat,o,amplitude)
        return self._from_components(next_state,b,shape,n),gate.reshape(b,n,-1).mean(1)

    def initial(self,brain):
        """The two inherited native brain matrices stay in the 360 brain coordinates."""
        if brain.shape[-1]!=320:raise ValueError('expected inherited brain state')
        return torch.cat((brain.new_zeros((*brain.shape[:-1],120)),brain,brain.new_zeros((*brain.shape[:-1],40))),-1)

    def split_field(self,h):
        if h.shape[-1]!=self.state_dim:raise ValueError('expected one 480-dimensional state')
        return h[...,:120],h[...,120:440],h[...,440:]

    def gaze_distribution(self,h,positions,available=None,prior=None):
        """The sole observation choice, with relative physical addresses.

        A causal next-available location is a prior, not an independent
        sequential processing route. The same learned eye/brain correction
        may choose that location or a different one. No unseen content enters
        the position score. Tensor fibers share one physical gaze.
        """
        if h.ndim>2:
            flat,shape,n=self._tensor_components(h);b=h.shape[0]
            pp=positions[:,None,:].expand(b,n,-1).reshape(b*n,-1)
            rr=None if prior is None else prior[:,None,:].expand(b,n,-1).reshape(b*n,-1)
            _,cc,mix=self.gaze_distribution(flat,pp,None,rr)
            center=cc.reshape(b,n,1).mean(1)
        else:
            eye,b,extra=self.split_field(h);brain=torch.cat((b,extra),-1)
            if self.coupling_rank:
                W=self.feedback_in.weight
                e=torch.nn.functional.linear(eye,W[:,:120]);br=torch.nn.functional.linear(brain,W[:,120:])
            else:
                e=torch.cat((eye,eye.new_zeros((eye.shape[0],360))),-1)
                br=torch.cat((eye.new_zeros(eye.shape),brain),-1)
            mix=self.gaze_brain_mix.sigmoid()
            shift=self.gaze_center((1-mix)*e+mix*br).tanh()
            center=shift if prior is None else (prior+2*shift).clamp(-1,1)
        score=-12*(positions-center).square()
        if available is not None:score=score.masked_fill(~available,-torch.inf)
        return score,center,mix

    def select_observation(self,h,packet,positions,available=None,*,sample=False,prior=None):
        """Only the selected data become visible to the eye and then brain."""
        scores,center,mix=self.gaze_distribution(h,positions,available,prior)
        choice=(torch.distributions.Categorical(logits=scores).sample() if sample else scores.argmax(-1))
        value=packet.gather(1,choice[:,None,None].expand(-1,1,packet.shape[-1])).squeeze(1)
        coord=positions.gather(1,choice[:,None]);size=coord.new_full(coord.shape,math.log1p(packet.shape[1]))
        value=value+self.position_effect(torch.cat((coord,size),-1))
        nxt,gate=self.advance_with_gate(h,value)
        return nxt,choice,scores,center,mix,gate

    def observation_features(self,h):
        if hasattr(self,'tensor_feedback'):return self.tensor_features(h)
        if h.ndim>2:
            flat,_,n=self._tensor_components(h)
            return self.observation_features(flat).reshape(h.shape[0],n,-1).mean(1)
        return self.feedback_in(h) if self.coupling_rank else h

    def observation_phase(self,h):
        # Angle is an actual eye-state coordinate. Its periodicity is carried
        # by sin/cos at the acquisition boundary; it is not an amplitude.
        if h.ndim==2:return h[:,:self.observation_phase_step.out_features]
        return h[:,:self.observation_phase_step.out_features,1,1,1]

    def with_observation_phase(self,h,angle):
        n=angle.shape[1]
        if h.ndim==2:return torch.cat((angle,h[:,n:]),1)
        # Preserve every other component. The designated tensor coordinate
        # is physical orientation, not an assigned semantic feature.
        result=h.clone();result[:,:n,1,1,1]=angle
        return result

    def next_observation_phase(self,h):
        change=self.observation_phase_step(self.observation_features(h))
        return self.observation_phase(h)+change

    def adaptive_observe(self,h,packet,lengths,*,sample=False,budget=None,demonstration=None):
        """One physical observation policy, including repeated and finer reads.

        The controller sees current eye/brain state, physical extent, coverage
        and elapsed time only. Content is obtained *after* selecting a region.
        Optional teacher demonstrations execute actual actions through this
        same interface during training; they never control autonomous tests.
        A coarse read returns an ordered zeroth/first moment of quantized
        samples; precise singleton reads retain the original coordinate.
        Dwell is repeated processing of an actual observation, not a second
        route. Finishing observation does not mean ending language expression.
        """
        source=packet if isinstance(packet,PhysicalObservationPacket) else PhysicalObservationPacket(packet,lengths)
        idx=source.index;valid=source.valid;pos=source.positions
        B,n=idx.shape;a=self.m+self.k
        if budget is None:budget=max(1,n*2+2)
        visits=torch.zeros_like(idx);finished=~valid.any(-1)
        cost=h.new_zeros(B);trace=[];actions=[];logps=[];gates=[]
        cursor=torch.zeros(B,device=h.device,dtype=torch.long)
        def choose(logits,demonstrated=None):
            dist=torch.distributions.Categorical(logits=logits)
            if demonstrated is None:v=dist.sample() if sample else logits.argmax(-1)
            else:
                v=torch.as_tensor(demonstrated,dtype=torch.long,device=logits.device).expand(logits.shape[0])
                if bool((~torch.isfinite(logits.gather(1,v[:,None]))).any()):raise ValueError('illegal teacher action')
            return v,dist.log_prob(v),dist.entropy()
        for tick in range(budget):
            if bool(finished.all()):break
            alive=~finished
            coverage=((visits>0)&valid).sum(-1).to(h.dtype)/lengths.clamp_min(1)
            meta=torch.stack((coverage,torch.full_like(coverage,tick/max(budget-1,1)),lengths.to(h.dtype).log1p()/8),-1)
            features=torch.cat((self.observation_features(h),meta),-1)
            raw=self.observation_action(features)
            shown=demonstration[tick] if demonstration is not None and tick<len(demonstration) else {}
            mode,extent,precision,dwell=raw.split(3,-1)
            # No coverage prerequisite for stopping. The policy may learn
            # to stop from real prediction improvement and physical cost.
            act,lp,ent=choose(mode,shown.get('mode'));act=torch.where(alive,act,torch.full_like(act,2))
            # Sequential next position is a neutral coordinate prior only;
            # it is independent of whether an address was ever observed.
            prior=pos.gather(1,cursor[:,None])
            safe=valid.clone();safe[:,0]|=~valid.any(-1)
            score,_,_=self.gaze_distribution(h,pos,safe,prior)
            # Every valid physical location, including previously observed
            # locations, remains legal. The decision depends on current state.
            center,loclp,locent=choose(score,shown.get('center'))
            width,wlp,we=choose(extent,shown.get('width'));prec,plp,pe=choose(precision,shown.get('precision'));stay,dlp,de=choose(dwell,shown.get('stay'))
            radius=torch.where(width==0,0,torch.where(width==1,(lengths//4).clamp_min(1),lengths))
            looking=(act==0)&alive
            thinking=(act==1)&alive
            angle=self.next_observation_phase(h)
            region=torch.zeros_like(valid)
            acquired_cost=h.new_zeros(B)
            stepstate=h;gate=h.new_zeros((B,a))
            for j in range(3):
                participating=looking&(stay>=j)
                if not bool(participating.any()):break
                # Dwell is physical resampling. The evolving brain can change
                # the angle between measurements of the same region.
                angle=self.next_observation_phase(stepstate)
                acquired=source.acquire(center,radius,prec,participating,angle)
                region=region|acquired.region;acquired_cost=acquired_cost+acquired.sample_cost
                observation=acquired.mean+self.observation_moment(acquired.ordered_moment)
                observation=observation+self.position_effect(torch.cat((acquired.position,lengths.to(h.dtype).log1p()[:,None]),1))
                updated,g=self.advance_with_gate(stepstate,observation)
                updated=self.with_observation_phase(updated,angle+self.observation_phase_feedback(observation))
                mask=participating.reshape(B,*([1]*(h.ndim-1)))
                stepstate=torch.where(mask,updated,stepstate)
                gate=torch.where(participating[:,None],g,gate)
            if bool(thinking.any()):
                internally=self.think(h,amplitude=(stay+1).to(h.dtype)) if h.ndim==5 and isinstance(self,MultimodeCoupledAlpha) else self.think(h)
                stepstate=torch.where(thinking.reshape(B,*([1]*(h.ndim-1))),internally,stepstate)
            h=stepstate
            visits=visits+region.to(visits.dtype)
            cursor=torch.where(looking,(center+1).remainder(lengths.clamp_min(1)),cursor)
            physical=acquired_cost+thinking.to(h.dtype)*.5
            cost=cost+physical
            logps.append((lp+looking.to(lp.dtype)*(loclp+wlp+plp+dlp)+thinking.to(lp.dtype)*dlp*int(h.ndim==5 and isinstance(self,MultimodeCoupledAlpha)))*alive)
            gates.append(gate);trace.append(h)
            actions.append(dict(mode=act,position=center,radius=radius,width=width,precision=prec,dwell=stay+1,features=features,region=region,phase=angle,physical_cost=physical,look=looking,alive=alive,mode_logits=mode,entropy=(ent+looking*(locent+we+pe+de))*alive))
            finished=finished|((act==2)&alive)
        states=torch.stack(trace,1) if trace else h[:,None][:,:0]
        return dict(state=h,trace=states,actions=actions,logp=logps,cost=cost,visits=visits,finished=finished,gates=gates)

    def observe_packet(self,h,o,lengths,*,read=True):
        result=self.adaptive_observe(h,o,lengths)
        states=result['trace'];gates=result['gates']
        gate=torch.stack(gates).mean() if gates else h.new_zeros(())
        choices=[row['position'] for row in result['actions']]
        return self.read(states) if read else None,result['state'],states,gate,choices

    def observe_single(self,h,o):
        # Actual own expression becomes available to the same eye interface.
        lens=torch.ones(o.shape[0],dtype=torch.long,device=o.device)
        source=PhysicalObservationPacket(o[:,None,:],lens)
        zero=torch.zeros_like(lens)
        angle=self.next_observation_phase(h)
        acquired=source.acquire(zero,zero,zero+2,lens.bool(),angle)
        nxt,_=self.advance_with_gate(h,acquired.mean)
        return self.with_observation_phase(nxt,angle+self.observation_phase_feedback(acquired.mean))

    def receive_eye(self,h,o):
        """Ordinary eye amplitude dynamics; no imposed global norm or bound."""
        eye,b,extra=self.split_field(h)
        brain=torch.cat((b,extra),-1)
        feedback=(self.feedback_eye(self.feedback_in(h)) if self.coupling_rank else
                  self.eye_recurrence(eye)+self.brain_eye(brain))
        v=o@self.eye_basis.T+feedback
        target=.5*eye+v
        return torch.cat((target,b,extra),-1)

    def eye_result(self,h):
        eye,_,_=self.split_field(h)
        return self.eye_output(eye)

    def transmission(self,h):
        z=(self.feedback_gate(self.feedback_in(h)) if self.coupling_rank else self.transfer_control(h))
        return z.clamp(0,1)

    def couple_brain(self,h,transfer=None,*,internal=False):
        eye,b,extra=self.split_field(h)
        if transfer is None:
            transfer=self.transmission(h)
        else:
            transfer=torch.as_tensor(transfer,dtype=h.dtype,device=h.device)
            if transfer.ndim==0:transfer=transfer.expand(h.shape[0])
            if transfer.ndim==1:transfer=transfer[:,None]
        result=self.eye_result(h)
        actual=transfer*result+self.extra_transfer(extra)
        if internal:actual=self.extra_transfer(extra)
        # Selective transmission and computation are independent of durable
        # parameter modification. The original brain relation receives no raw
        # external observation except what was computed and read from the eye.
        brain=super().advance(b,actual)
        # The additional 40 coordinates are themselves a native relation,
        # coupled bidirectionally to the inherited brain and eye.
        X=extra.reshape(-1,5,8)
        z=self.extra_target(torch.cat((transfer.mean(-1,keepdim=True)*eye,brain,extra),-1))
        q,phase=z.tanh().split((5,8),-1)
        direction=unit(phase)
        residual=q/math.sqrt(5)-mv(X,direction)
        Y=open_residual_flow(X,residual,direction,self.duration.tanh()).flatten(1)
        return torch.cat((eye,brain,Y),-1),transfer,result

    def advance(self,h,o,e=None,*,amplitude=None):
        # External input and brain computation are no longer one operation:
        # this convenience path explicitly runs both in the correct order.
        return self.advance_with_gate(h,o,amplitude)[0]

    def advance_with_gate(self,h,o,amplitude=None):
        if h.ndim>2:return self.tensor_advance(h,o,amplitude)
        next_eye=self.receive_eye(h,o)
        brain,gate,_=self.couple_brain(next_eye,amplitude)
        return brain,gate

    def think(self,h,amplitude=1.):
        if h.ndim>2:
            flat,shape,n=self._tensor_components(h)
            if torch.is_tensor(amplitude) and amplitude.ndim:amplitude=amplitude[:,None].expand(h.shape[0],n).reshape(-1)
            return self._from_components(self.think(flat,amplitude),h.shape[0],shape,n)
        # Independent brain continuation does not request an external sample.
        return self.couple_brain(h,transfer=amplitude,internal=True)[0]

    def predict_observation(self,h):
        if h.ndim>2:
            flat,shape,n=self._tensor_components(h)
            return self.predict_observation(flat).reshape(h.shape[0],n,-1).mean(1)
        _,b,extra=self.split_field(h)
        return self.future_readout(torch.cat((b,extra),-1))

    def read(self,h):
        if h.shape[-1] not in (320,480):
            # Last three axes are the order-three state element; all positions
            # and token traces retain their original physical ordering.
            prefix=h.shape[:-4];n=math.prod(h.shape[-3:]);flat=h.reshape(-1,480,n).transpose(1,2).reshape(-1,480)
            return self.read(flat).reshape(*prefix,n,self.vocab_size).mean(-2)
        if h.shape[-1]==320:return super().read(h)
        _,b,extra=self.split_field(h)
        return super().read(b)+self.extra_language(extra)

    def forward(self,x,h=None,details=False):
        o=self.direction(x)
        if h is None:h=self.initial(o.new_zeros((o.shape[0],320)))
        return self.advance_directions(o,torch.full((o.shape[0],),o.shape[1],device=o.device),h) if details else self.advance_directions(o,torch.full((o.shape[0],),o.shape[1],device=o.device),h)[0]

    def advance_directions(self,o,lengths,h,read=True):
        return self.observe_packet(h,o,lengths,read=read)[:3]

    def advance_generated_directions(self,o,lengths,h,read=True):
        states=[]
        for j in range(o.shape[1]):
            nxt=self.observe_single(h,o[:,j]);valid=(j<lengths).reshape(h.shape[0],*([1]*(h.ndim-1)))
            h=torch.where(valid,nxt,h);states.append(h)
        trace=torch.stack(states,1) if states else h.new_empty((h.shape[0],0,*h.shape[1:]))
        return self.read(trace) if read else None,h,trace

    def generated(self,x,h):
        o=self.direction(x)+self.action_delta
        lengths=torch.full((o.shape[0],),o.shape[1],device=o.device)
        return self.advance_generated_directions(o,lengths,h)


def migrate_coupled_eye_brain(parent, initial_state, coupling_rank=16,gaze=True):
    """Copy inherited native parameters, expand the evolving field without
    introducing a second learned model. Does not overwrite the parent."""
    candidate=CoupledEyeBrainAlpha(parent.symbols,parent.condition_rank,parent.normalization_reference_m,coupling_rank=coupling_rank,gaze=gaze).to(parent.code)
    old=parent.state_dict();new=candidate.state_dict()
    with torch.no_grad():
        for k,x in old.items():
            if k in new and x.shape==new[k].shape:new[k].copy_(x)
        candidate.load_state_dict(new)
    for attr in ('eye_mix','residual_transport_strength','endpoint_transport_mix','endpoint_innovation_mix','curvature_transport_mix','closed_exposure_mix'):
        setattr(candidate,attr,getattr(parent,attr))
    return candidate,candidate.initial(initial_state)


class MultimodeCoupledAlpha(CoupledEyeBrainAlpha):
    """Genuine multilinear relation field, not eight scalar state copies.

    A tensor X[i,j,a,b,c] is matricized as X[(i,a),(j,b,c)]. The native
    Riccati contraction G-X G^T X sums over the compound indices; hence one
    changed internal component can affect other tensor components. No axis
    is assigned a semantic role. The chosen matricization is an explicit
    testable algebraic representation, not a claim of uniqueness.
    """
    def __init__(self,symbols=(),condition_rank=0,normalization_reference_m=40,coupling_rank=16):
        super().__init__(symbols,condition_rank,normalization_reference_m,coupling_rank,True)
        r=coupling_rank;a=self.m+self.k
        def tparam(*shape):return nn.Parameter(torch.randn(*shape)*.002)
        self.tensor_feedback=tparam(r,480,2,2,2)
        self.tensor_eye_input=tparam(120,a,2,2,2)
        self.tensor_eye_feedback=tparam(120,r,2,2,2)
        self.tensor_eye_output=tparam(a,120,2,2,2)
        self.tensor_target=tparam(45,r,2)
        self.tensor_phase=tparam(8,r,2,2)
        self.tensor_brain_read=tparam(2,2,2)
        # Brain predictions of real communicative consequences; the mouth
        # itself remains a deterministic codec, never a semantic learner.
        self.tensor_expression_effect=tparam(2,360,2,2,2)
        self.expression_effect_bias=nn.Parameter(torch.zeros(2))
        # External physical coordinates, not a semantic subdivision of the
        # brain. Roles: future world observation, desired outcome, and
        # predicted actual outcome of a complete contemplated action.
        self.tensor_world_intent=tparam(6,2,360,2,2,2)
        self.world_intent_bias=nn.Parameter(torch.zeros(6,2))

        self.tensor_exposure=nn.Linear(r,1)
        self.register_buffer('tensor_unit',torch.zeros(2,2,2))
        self.tensor_unit[0,0,0]=1
        self.initialize_tensor_coordinates()

    @torch.no_grad()
    def initialize_tensor_coordinates(self):
        self.tensor_feedback[...,0,0,0].copy_(self.feedback_in.weight)
        self.tensor_eye_input[...,0,0,0].copy_(self.eye_basis)
        self.tensor_eye_feedback[...,0,0,0].copy_(self.feedback_eye.weight)
        self.tensor_eye_output[...,0,0,0].copy_(self.eye_output.weight)
        self.tensor_brain_read[0,0,0]=1
        self.tensor_exposure.weight.zero_();self.tensor_exposure.bias.fill_(0.)
        self.feedback_gate.bias.fill_(2.2)

    def tensorize(self,h,shape=(2,2,2),perturb=0.,seed=480):
        if tuple(shape)!=(2,2,2):raise ValueError('current native tensor candidate uses three axes of length two')
        return h[...,None,None,None]*self.tensor_unit

    def tensor_features(self,h):
        return torch.einsum('bixyz,rixyz->br',h,self.tensor_feedback)

    def brain_projection(self,h):
        return torch.einsum('...ixyz,xyz->...i',h,self.tensor_brain_read)

    def receive_eye(self,h,o):
        if h.shape[1:]!=(480,2,2,2):raise ValueError('multimode candidate needs a 480-position tensor field')
        f=self.tensor_features(h)
        v=torch.einsum('bo,ioxyz->bixyz',o,self.tensor_eye_input)+torch.einsum('br,irxyz->bixyz',f,self.tensor_eye_feedback)
        e=.5*h[:,:120]+v
        # Phase is a separate coordinate from the observed amplitudes.
        return self.with_observation_phase(torch.cat((e,h[:,120:]),1),self.observation_phase(h))

    def eye_result(self,h):
        return torch.einsum('bixyz,oixyz->bo',h[:,:120],self.tensor_eye_output)

    def transmission(self,h):
        # Smooth continuous directional selection is trainable away from hard
        # clamp saturation. Explicit zero/full transfer can still be requested.
        return self.feedback_gate(self.tensor_features(h)).sigmoid()

    def gaze_distribution(self,h,positions,available=None,prior=None):
        eye=torch.einsum('bixyz,rixyz->br',h[:,:120],self.tensor_feedback[:,:120])
        brain=torch.einsum('bixyz,rixyz->br',h[:,120:],self.tensor_feedback[:,120:])
        mix=self.gaze_brain_mix.sigmoid()
        shift=self.gaze_center((1-mix)*eye+mix*brain).tanh()
        center=shift if prior is None else (prior+2*shift).clamp(-1,1)
        score=-12*(positions-center).square()
        if available is not None:score=score.masked_fill(~available,-torch.inf)
        return score,center,mix

    @staticmethod
    def unfold_tensor(X,rows):
        return X.reshape(-1,rows,8,2,2,2).permute(0,1,3,2,4,5).reshape(-1,rows*2,32)

    @staticmethod
    def fold_tensor(X,rows):
        return X.reshape(-1,rows,2,8,2,2).permute(0,1,3,2,4,5).reshape(-1,rows*8,2,2,2)

    def tensor_open(self,X,target,b,rate):
        # Same primitive as scalar alpha but contractions now run over both
        # external relation and internal tensor axes. Negative direction
        # correction remains a learnable signed tangent action.
        residual=target-mv(X,b)
        g=mv(X.transpose(-1,-2),residual)
        g=g-(b*g).sum(-1,keepdim=True)*b
        S=X.transpose(-1,-2)@X
        v=g-mv(S,g);v=v-(b*v).sum(-1,keepdim=True)*b
        b=unit(b+self.evidence_step.tanh()*v)
        q=mv(X,b);r=target-q
        if self.residual_transport_strength:r=innovation_residual(q,r,self.residual_transport_strength)
        # Exposure from the full relation tensor is independent of phase norm.
        fraction=-torch.expm1(-rate.abs())
        endpoint=bounded_relation_endpoint(q,fraction*r)
        return rational_open_flow(X,endpoint_boost_coordinate(q,endpoint),b)

    def couple_brain(self,h,transfer=None,*,internal=False,time_scale=1.):
        eye=h[:,:120];b0=h[:,120:440];extra=h[:,440:]
        if transfer is None:transfer=self.transmission(h)
        else:
            transfer=torch.as_tensor(transfer,dtype=h.dtype,device=h.device)
            if transfer.ndim==0:transfer=transfer.expand(h.shape[0])
            if transfer.ndim==1:transfer=transfer[:,None]
        result=self.eye_result(h)
        observed=torch.zeros_like(result) if internal else transfer*result
        # The old learned conditional effect remains available at the scalar
        # embedding, while all tensor coordinates participate in common modes.
        scalar=self.brain_projection(h)
        z=self.interaction(scalar[:,120:440],observed+self.extra_transfer(scalar[:,440:]))
        z=z/(1+z.square().mean(-1,keepdim=True)).sqrt();ar,br=z.split((40,8),-1)
        active=h if not internal else torch.cat((torch.zeros_like(eye),h[:,120:]),1)
        if not internal:active=torch.cat((eye*transfer.mean(-1,keepdim=True)[:,:,None,None,None],h[:,120:]),1)
        features=self.tensor_features(active)
        ar=torch.cat((ar,ar.new_zeros((ar.shape[0],5))),-1)
        left=ar[:,:,None]*self.tensor_unit[:,0,0]+torch.einsum('br,ira->bia',features,self.tensor_target)
        right=br[:,:,None,None]*self.tensor_unit[0]+torch.einsum('br,irxy->bixy',features,self.tensor_phase)
        phase=unit(right.tanh().reshape(-1,32));rate=self.tensor_exposure(features).sigmoid()*self.duration.tanh().abs()
        if internal:
            scale=torch.as_tensor(time_scale,device=h.device,dtype=h.dtype)
            if scale.ndim==0:scale=scale.expand(len(h))
            scale=scale.reshape(len(h),1).clamp_min(0.)
            rate=rate*scale
        blocks=[]
        for start,rows in ((0,20),(20,20),(40,5)):
            source=(b0[:,start*8:(start+rows)*8] if start<40 else extra)
            X=self.unfold_tensor(source,rows)
            target=left[:,start:start+rows].tanh().reshape(-1,rows*2)/math.sqrt(rows)
            blocks.append(self.tensor_open(X,target,phase,rate))
        # Existing coupled right action on the actual extended matrices, not
        # eight separate scalar slices. The extra relation shares all modes.
        pair=torch.stack(blocks[:2],1)
        if internal:
            # The closed right action also needs a zero-time identity.
            # Cayley generator of the existing polar rotation: the same
            # rotation at unit time, a norm-preserving varied-time action.
            _,R,*_=local_reorganize(pair,details=True)
            I=torch.eye(R.shape[-1],device=R.device,dtype=R.dtype)
            omega=torch.linalg.solve((R+I).transpose(-1,-2),(R-I).transpose(-1,-2)).transpose(-1,-2)
            omega=.5*(omega-omega.transpose(-1,-2))
            pulse=scale[:,None,:,None]*omega
            rotation=torch.linalg.solve(I-pulse,I+pulse)
            closed=pair@rotation
        else:closed=local_reorganize(pair)
        out=torch.cat((eye,self.fold_tensor(closed[:,0],20),self.fold_tensor(closed[:,1],20),self.fold_tensor(blocks[2],5)),1)
        return out,transfer,result

    def advance_with_gate(self,h,o,amplitude=None):
        return self.couple_brain(self.receive_eye(h,o),amplitude)[:2]

    def think(self,h,amplitude=1.):
        # Internal time is independent of the eye-to-brain transfer gate.
        return self.couple_brain(h,internal=True,time_scale=amplitude)[0]

    def predict_observation(self,h):
        return self.future_readout(self.brain_projection(h)[:,120:])

    def predict_expression_effect(self,h,utterance_ids):
        """Predict consequences of a contemplated/emitted utterance by the
        same internal state transition, before external feedback is revealed.
        Selected output tokens become available as own observations; the
        deterministic codec supplies text, not inferred meaning.
        """
        prospective=self.prospective_expression_state(h,utterance_ids)
        return torch.einsum('bixyz,kixyz->bk',prospective[:,120:],self.tensor_expression_effect)+self.expression_effect_bias

    def prospective_action_state(self,h,action_directions):
        """Common physical action preview, independent of language.
        A caller supplies physical action directions, not semantic targets.
        Internal thought may also advance without any external action.
        """
        prospective=h
        for j in range(action_directions.shape[1]):
            prospective=self.observe_single(prospective,action_directions[:,j])
        return prospective

    def prospective_expression_state(self,h,utterance_ids):
        # Language is merely one external action interface to the same brain.
        return self.prospective_action_state(h,self.direction(utterance_ids)+self.action_delta)

    def expression_path(self,h,ids,*,completed):
        """Actual or teacher-demonstrated external action sequence.
        Input ids are already chosen symbols, not a semantic decoder.
        A nonterminated sequence never receives a fabricated end action.
        """
        events=list(ids)+([0] if completed else [])
        current=h;decisions=[];effect_scores=[]
        for event in events:
            index=torch.tensor([event],device=h.device)
            z=self.read(current).log_softmax(-1)
            current=self.observe_single(current,self.direction(index)+self.action_delta)
            effect=torch.einsum('bixyz,kixyz->bk',current[:,120:],self.tensor_expression_effect)+self.expression_effect_bias
            decisions.append(z[0,event]);effect_scores.append(effect)
        final=torch.einsum('bixyz,kixyz->bk',current[:,120:],self.tensor_expression_effect)+self.expression_effect_bias
        return dict(logprob=torch.stack(decisions).mean() if decisions else None,
                    final_effect=final,steps=effect_scores)

    def learn_expression_loss(self,h,teacher_ids,actual_ids,*,semantic_success,actual_stopped,actual_effect_quality=None):
        """Teacher imitation plus actual externally verified communication.
        Completion is semantic success AND a deliberate end, never just EOS.
        Real feedback changes the brain's shared action scores and predicted
        consequences. The mouth has no trainable parameters.
        """
        teacher=self.expression_path(h,teacher_ids,completed=bool(teacher_ids))
        actual=self.expression_path(h,actual_ids,completed=bool(actual_ids) and actual_stopped)
        quality=semantic_success if actual_effect_quality is None else actual_effect_quality
        target=h.new_tensor([[float(quality),float(semantic_success and actual_stopped)]])
        bce=torch.nn.functional.binary_cross_entropy_with_logits
        outcome=bce(actual['final_effect'],target)+bce(teacher['final_effect'],torch.ones_like(target))
        # Every demonstrated prefix can be continued. Only the demonstrated
        # finished utterance receives the positive completion supervision.
        if len(teacher['steps'])>1:
            early=torch.cat(teacher['steps'][:-1],0)[:,1]
            outcome=outcome+bce(early,torch.zeros_like(early))
        imitate=-teacher['logprob'] if teacher['logprob'] is not None else outcome.new_zeros(())
        decision=imitate.new_zeros(())
        if actual['logprob'] is not None:
            if semantic_success and actual_stopped:decision=-actual['logprob']
            else:
                # Finite contrast of the actual failed expression against
                # the teacher demonstration, rather than a reward for EOS.
                decision=torch.nn.functional.softplus(actual['logprob']-teacher['logprob']) if teacher['logprob'] is not None else decision
        return imitate+.35*outcome+.35*decision,dict(meaning=float(target[0,0]),complete=float(target[0,1]),predicted=actual['final_effect'].detach().sigmoid().tolist()[0],imitation=float(imitate.detach()),outcome=float(outcome.detach()),decision=float(decision.detach()))

    def world_intent_prediction(self,h):
        """The same brain predicts development and an intended effect.
        The physical two-dimensional interface belongs to this course's
        world, not to internal semantic slots. Neither value is an input
        supplied by the teacher at autonomous decision time.
        """
        values=torch.einsum('bixyz,rkixyz->brk',h[:,120:],self.tensor_world_intent)+self.world_intent_bias
        return values[:,0],values[:,1].tanh()

    def predict_participant_intention(self,h):
        # Another actor's intended real effect is a condition of the world.
        # It is separately predicted by the same distributed brain, never
        # copied into the brain's own desired outcome.
        return (torch.einsum('bixyz,kixyz->bk',h[:,120:],self.tensor_world_intent[3])+self.world_intent_bias[3]).tanh()

    def predict_actual_action_outcome(self,prospective,baseline):
        # Predict external displacement attributable to this action path.
        # Independent internal thought is included in the counterfactual
        # baseline, never mistaken for external motion.
        difference=prospective[:,120:]-baseline[:,120:]
        return 2*(0.5*(torch.einsum('bixyz,kixyz->bk',difference,self.tensor_world_intent[2])+self.world_intent_bias[2])).tanh()

    def plan_score(self,prospective,baseline,natural,goal,affinity):
        effect=self.predict_actual_action_outcome(prospective,baseline)
        confidence=torch.einsum('bixyz,kixyz->bk',prospective[:,120:],self.tensor_expression_effect)+self.expression_effect_bias
        understood,completion=confidence.sigmoid().unbind(-1)
        # All these readouts have COMMON external outcome coordinates.
        # Prediction without intervention is not a desired outcome or an
        # action effect. The causal intervention adds its predicted change.
        final=natural+effect
        mismatch=(final-goal).square().sum(-1)
        # Compare actual expected goal attainment without penalizing
        # intervention, speech, or the length of an action. Symbol affinity
        # can propose candidates but does not decide between futures.
        # The displacement is trained on observed outcomes, including
        # ignored interventions. Multiplying it by response probability again
        # would count failed responses twice. The response prediction remains
        # separately learnable, but does not double-discount actual effects.
        score=-mismatch
        return score,effect,completion

    def plan_expression(self,h,legal_fn,*,max_actions,beam_width=5,proposal_width=16,thought_budget=1):
        """Contemplate completed action paths before any external emission.
        The physical action readout proposes possible actions. Whole-path
        terminal consequences, NOT next-token probability, select a plan.
        An independent internal-thought proposal may be chosen instead of
        immediate action. Budget bounds resources, not expression length.
        """
        if h.shape[0]!=1 or max_actions<1:raise ValueError('one brain and positive planning budget')
        world,goal=self.world_intent_prediction(h)
        roots=[(h,0)];inner=h
        for tick in range(thought_budget):
            inner=self.think(inner);roots.append((inner,tick+1))
        # Tuple contains attained prospective state, planned emitted symbols,
        # action proposal affinity, and internal thought count.
        live=[(state,[],0.,tick,state) for state,tick in roots]
        # Genuine deliberate nonintervention: no synthetic end action and
        # no mouth call; the world is predicted to continue naturally.
        # No emission is evaluated by the same brain prediction of actual
        # complete communication success (not by physical position error).
        natural_quality=(torch.einsum('bixyz,kixyz->bk',h[:,120:],self.tensor_expression_effect)+self.expression_effect_bias).sigmoid()
        natural_score=float(natural_quality[0,1])
        terminal=[(natural_score,[],0,natural_score,[0.]*goal.shape[-1],0.)];considered=0
        for depth in range(max_actions+1):
            if not live:break
            states=torch.cat([v[0] for v in live],0)
            raw=self.read(states).log_softmax(-1)
            parent=[];event=[];next_affinity=[];prefixes=[];ticks=[];is_end=[]
            for i,(_,prefix,prior,thinks,_) in enumerate(live):
                allowed,complete=legal_fn(self,prefix)
                if complete and prefix:
                    parent.append(i);event.append(0);next_affinity.append(prior+float(raw[i,0]));prefixes.append(prefix);ticks.append(thinks);is_end.append(True)
                if depth<max_actions:
                    ids=torch.tensor([int(x) for x in allowed if int(x)!=0],device=h.device)
                    if len(ids):
                        best=ids[raw[i,ids].topk(min(proposal_width,len(ids))).indices]
                        for k in best.tolist():
                            parent.append(i);event.append(k);next_affinity.append(prior+float(raw[i,k]));prefixes.append(prefix+[k]);ticks.append(thinks);is_end.append(False)
            if not event:break
            p=torch.tensor(parent,device=h.device);a=torch.tensor(event,device=h.device)
            nextstate=self.observe_single(states.index_select(0,p),self.direction(a)+self.action_delta)
            affinities=h.new_tensor([v/max(len(prefix)+int(end),1) for v,prefix,end in zip(next_affinity,prefixes,is_end)])
            baselines=torch.cat([v[4] for v in live],0).index_select(0,p)
            # Actual complete semantic outcome is a single joint event;
            # do not multiply its probability again or reuse a position cost.
            effects=(torch.einsum('bixyz,kixyz->bk',nextstate[:,120:],self.tensor_expression_effect)+self.expression_effect_bias).sigmoid()
            completion=effects[:,1]
            scores=completion
            outcomes=self.predict_actual_action_outcome(nextstate,baselines)
            considered+=len(event)
            continuations=[]
            for j in range(len(event)):
                record=(float(scores[j]),prefixes[j],ticks[j],float(completion[j]),outcomes[j].tolist(),float(affinities[j]))
                if is_end[j]:terminal.append(record)
                else:continuations.append((float(affinities[j]),j))
            # A resource-bounded proposal frontier; each completion remains
            # in the whole-plan comparison. It is not emitted as a token.
            continuations.sort(reverse=True)
            live=[(nextstate[j:j+1],prefixes[j],next_affinity[j],ticks[j],baselines[j:j+1]) for _,j in continuations[:beam_width]]
        if not terminal:
            return dict(ids=[],stopped=False,goal=goal[0].tolist(),world=world[0].tolist(),forecast=None,thoughts=0,considered=considered,plans=0)
        terminal.sort(key=lambda row:row[0],reverse=True)
        score,ids,thoughts,complete,effect,affinity=terminal[0]
        forecast=(world[0]+world.new_tensor(effect)).tolist()
        return dict(ids=ids,stopped=True,intervened=bool(ids),goal=goal[0].tolist(),world=world[0].tolist(),forecast=forecast,effect=effect,thoughts=thoughts,considered=considered,plans=len(terminal),completion=complete if ids else None,score=score,alternatives=[dict(ids=x[1],forecast=(world[0]+world.new_tensor(x[4])).tolist(),effect=x[4],score=x[0],thoughts=x[2],stopped=True,intervened=bool(x[1])) for x in terminal[:4]])

    def episode_action_difference(self,h,states):
        # Same native evolution with zero actuator input is the matched
        # counterfactual clock step. Do not learn the common autonomous
        # drift of all actions as if it were a causal intervention effect.
        neutral=self.prospective_action_state(h,h.new_zeros(len(h),1,self.m+self.k))
        change=states[:,:,120:]-neutral[:,None,120:]
        return torch.cat((torch.zeros_like(change[:,:1]),change[:,1:]),1)

    def preview_episode_actions(self,h,available):
        # Stop commits no new physical action; every other choice uses
        # the same native action evolution. Inquiry is one of those choices.
        # Value is measured against actual no-further-intervention outcomes.
        if available.ndim != 2 or available.shape[1] != self.m+self.k:
            raise ValueError('invalid physical action interface')
        b=len(h);k=len(available)
        roots=h[:,None].expand(b,k,*h.shape[1:]).reshape(b*k,*h.shape[1:])
        directions=available[None].expand(b,-1,-1).reshape(b*k,1,-1)
        next_states=self.prospective_action_state(roots,directions).reshape(b,k,*h.shape[1:])
        states=torch.cat((h[:,None],next_states),1)
        change=self.episode_action_difference(h,states)
        # Actual terminal displacement and its second moment share the
        # external coordinates of the brain's natural and intended future.
        # E[goal-distance improvement] = 2 E[(G-W)·D] - E[||D||²].
        # The residual captures information-mediated correlation and any
        # remaining discrepancy measured from actual full trajectories.
        delta=torch.einsum('bnixyz,kixyz->bnk',change,self.tensor_world_intent[5])
        extra=torch.einsum('bnixyz,kixyz->bnk',change,self.tensor_world_intent[4])
        world,goal=self.world_intent_prediction(h)
        energy=delta.square().sum(-1)+extra[:,:,1].clamp_min(0)
        gain=2*((goal-world)[:,None]*delta).sum(-1)-energy+extra[:,:,0]
        moments=torch.stack((gain,energy),dim=-1)
        return states,moments

    def plan_episode_action(self,h,available):
        state,moments=self.preview_episode_actions(h,available)
        chosen=moments[:,:,0].argmax(1)
        attained=state[torch.arange(len(h),device=h.device),chosen]
        return chosen,attained,moments

    def plan_physical_actions(self,h,available,*,horizon=2,thought_budget=1,continuing_intent=None):
        """Goal-directed nonverbal action through physical affordances.
        Available directions are actual actuator interface inputs, not
        known effects or target labels. The same brain previews native
        action dynamics and compares complete external future outcomes.
        No characters or language readout participate.
        """
        import itertools
        if available.ndim!=2 or available.shape[1]!=(self.m+self.k) or horizon<1:
            raise ValueError('invalid physical action interface')
        world,goal=self.world_intent_prediction(h)
        inferred_other=self.predict_participant_intention(h)
        # A continuing intention is the brain's own previously formed goal
        # for this same episode, not a teacher-supplied target. A new
        # episode may independently form an intention.
        if continuing_intent is not None:goal=continuing_intent
        B=len(h);natural_score=-(world-goal).square().sum(-1)
        best_score=natural_score.clone()
        best_effect=torch.zeros_like(world);best_future=world.clone()
        chosen=[[] for _ in range(B)];chosen_thought=[0]*B;count=1
        inner=h
        for tick in range(thought_budget+1):
            if tick:inner=self.think(inner)
            for length in range(1,horizon+1):
                paths=list(itertools.product(range(len(available)),repeat=length))
                ids=torch.tensor(paths,device=h.device,dtype=torch.long)
                root=inner[:,None].expand(B,len(paths),*inner.shape[1:]).reshape(B*len(paths),*inner.shape[1:])
                actions=available[ids][None].expand(B,-1,-1,-1).reshape(B*len(paths),length,available.shape[1])
                after=self.prospective_action_state(root,actions)
                base=world[:,None].expand(B,len(paths),-1).reshape(B*len(paths),-1)
                target=goal[:,None].expand(B,len(paths),-1).reshape(B*len(paths),-1)
                score,effect,_=self.plan_score(after,root,base,target,h.new_zeros(B*len(paths)))
                score=score.reshape(B,len(paths))
                effect=effect.reshape(B,len(paths),-1)
                index=score.argmax(-1)
                picked=score.gather(1,index[:,None])[:,0]
                for j in range(B):
                    if float(picked[j])>float(best_score[j]):
                        best_score[j]=picked[j];best_effect[j]=effect[j,index[j]]
                        best_future[j]=world[j]+best_effect[j]
                        chosen[j]=list(paths[int(index[j])]);chosen_thought[j]=tick
                count+=len(paths)
        records=[dict(actions=chosen[i],thoughts=chosen_thought[i],world=world[i].tolist(),
                      goal=goal[i].tolist(),other_intent=inferred_other[i].tolist(),effect=best_effect[i].tolist(),forecast=best_future[i].tolist(),
                      intervened=bool(chosen[i]),score=float(best_score[i]),natural_score=float(natural_score[i]),expected_gain=float(best_score[i]-natural_score[i]),plans=count)
                 for i in range(B)]
        return records

    def execute_physical_plan(self,h,available,plan):
        actual=h
        for _ in range(int(plan.get('thoughts',0))):actual=self.think(actual)
        if plan['actions']:
            ids=torch.tensor(plan['actions'],device=h.device)
            actual=self.prospective_action_state(actual,available[ids][None])
        return actual

    def execute_plan_state(self,h,plan):
        """Commit only the chosen native actions, then receive real external
        feedback on this attained state. Speculative branches never write it.
        """
        actual=h
        for _ in range(int(plan.get('thoughts',0))):actual=self.think(actual)
        if plan.get('intervened',bool(plan.get('ids'))):
            ids=list(plan['ids'])+([0] if plan['stopped'] else [])
            utterance=torch.tensor([ids],device=h.device,dtype=torch.long)
            actual=self.prospective_expression_state(actual,utterance)
        return actual

    def choose_expression_batch(self,h,legal,log_prob=None):
        """Same full physical action choice, batching independent previews.

        Every transport-legal event is considered for the corresponding brain.
        The chunk size is only a memory boundary; no semantic shortlist.
        """
        if any(not group for group in legal):raise ValueError('no physically legal expression')
        if log_prob is None:log_prob=self.read(h).log_softmax(-1)
        row=torch.repeat_interleave(torch.arange(len(legal),device=h.device),torch.tensor([len(g) for g in legal],device=h.device))
        ids=torch.tensor([k for group in legal for k in group],dtype=torch.long,device=h.device)
        parts=[]
        for indices,block in zip(row.split(192),ids.split(192)):
            consequence=self.predict_expression_effect(h.index_select(0,indices),block[:,None])
            quality=torch.nn.functional.logsigmoid(consequence[:,0])
            completion=torch.where(block==0,torch.nn.functional.logsigmoid(consequence[:,1]),torch.zeros_like(quality))
            parts.append(log_prob[indices,block]+quality+completion)
        scores=torch.cat(parts);result=[];offset=0
        for group in legal:
            j=int(scores[offset:offset+len(group)].argmax())
            result.append(int(group[j]));offset+=len(group)
        return result

    def choose_expression(self,h,legal,log_prob=None):
        if log_prob is not None:log_prob=log_prob.reshape(1,-1)
        return self.choose_expression_batch(h,[legal],log_prob)[0]

    def read(self,h):
        # Brain chooses external symbols through the shared language action
        # coordinates. The physical mouth itself has no persistent state.
        if h.shape[-3:]==(2,2,2):h=self.brain_projection(h)
        return super().read(h)


def migrate_multimode(parent,initial_state):
    m=MultimodeCoupledAlpha(parent.symbols,parent.condition_rank,parent.normalization_reference_m,16).to(parent.code)
    old=parent.state_dict();new=m.state_dict()
    with torch.no_grad():
        for k,x in old.items():
            if k in new and new[k].shape==x.shape:new[k].copy_(x)
        m.load_state_dict(new);m.initialize_tensor_coordinates()
        # Superseded scalar coupling weights only initialized the tensor
        # maps. Do not leave them as unused trainable branches.
        del m.feedback_in,m.feedback_eye,m.eye_output,m.extra_target
    for attr in ('eye_mix','residual_transport_strength','endpoint_transport_mix','endpoint_innovation_mix','curvature_transport_mix','closed_exposure_mix'):
        setattr(m,attr,getattr(parent,attr))
    return m,m.tensorize(m.initial(initial_state))
