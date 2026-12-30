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

    def __init__(self,symbols=(),condition_rank=0,normalization_reference_m=40,coupling_rank=0,gaze=False):
        super().__init__(symbols,rel_m=20,normalization_reference_m=normalization_reference_m,condition_rank=condition_rank)
        a=self.m+self.k
        # A nonsemantic orthonormal physical encoding, used only to initialize
        # a lossless coupling of the old effective observation with the eye.
        generator=torch.Generator().manual_seed(480120360)
        basis=torch.linalg.qr(torch.randn(120,a,generator=generator,dtype=torch.float64)).Q.float()
        self.register_buffer('eye_basis',basis)
        self.coupling_rank=coupling_rank
        self.gaze_enabled=gaze
        if gaze and not coupling_rank:raise ValueError("gaze shares learned low-rank feedback modes")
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
        if gaze:
            self.gaze_center=nn.Linear(coupling_rank,1)
            self.gaze_brain_mix=nn.Parameter(torch.tensor(-1.0986122887))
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

    def gaze_distribution(self,h,positions,available=None):
        """Choose a physical observation location BEFORE reading its contents.

        Both eye and brain have independent contributions through their shared
        low-rank modes. The brain contribution is a learnable bounded mixture.
        positions are relative physical locations, never per-sample memory IDs.
        """
        if not self.gaze_enabled:raise ValueError('gaze not enabled')
        eye,b,extra=self.split_field(h)
        W=self.feedback_in.weight
        e=torch.nn.functional.linear(eye,W[:,:120])
        brain=torch.nn.functional.linear(torch.cat((b,extra),-1),W[:,120:])
        mix=self.gaze_brain_mix.sigmoid()
        center=self.gaze_center((1-mix)*e+mix*brain).tanh()
        score=-12*(positions-center).square()
        if available is not None:score=score.masked_fill(~available,-torch.inf)
        return score,center,mix

    def select_observation(self,h,packet,positions,available=None,*,sample=False):
        """Only the selected external row reaches the eye; all other rows
        remain unread, and the selected eye result is then transmitted normally.
        """
        scores,center,mix=self.gaze_distribution(h,positions,available)
        choice=(torch.distributions.Categorical(logits=scores).sample() if sample else scores.argmax(-1))
        value=packet.gather(1,choice[:,None,None].expand(-1,1,packet.shape[-1])).squeeze(1)
        eye=self.receive_eye(h,value)
        nxt,gate,_=self.couple_brain(eye)
        return nxt,choice,scores,center,mix,gate

    def receive_eye(self,h,o):
        """Input is first processed *within the eye*. No brain coordinate is changed.

        The eye is represented in the interior of the native matrix ball.
        E=eta V/sqrt(1+||V||_F^2), V=J o+F_e(Eold)+F_b(Bold).
        This is the direct endpoint of the matrix Riccati action: translate
        old E to zero and zero to target E with opposite/forward hyperbolic
        boosts. The direct endpoint eliminates redundant exact transformations.
        """
        eye,b,extra=self.split_field(h)
        brain=torch.cat((b,extra),-1)
        feedback=(self.feedback_eye(self.feedback_in(h)) if self.coupling_rank else
                  self.eye_recurrence(eye)+self.brain_eye(brain))
        v=o@self.eye_basis.T+feedback
        eta=.5
        target=eta*v/(1+v.square().sum(-1,keepdim=True)).sqrt()
        return torch.cat((target,b,extra),-1)

    def eye_result(self,h):
        eye,_,_=self.split_field(h)
        # Invert the actual bounded coordinate, not the raw input buffer.
        v=eye/(.25-eye.square().sum(-1,keepdim=True)).clamp_min(1e-10).sqrt()
        return self.eye_output(v)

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
        states=[]
        for j in range(o.shape[1]):
            nxt=self.advance(h,o[:,j]);valid=(j<lengths).reshape(h.shape[0],*([1]*(h.ndim-1)))
            h=torch.where(valid,nxt,h);states.append(h)
        trace=torch.stack(states,1) if states else h.new_empty((h.shape[0],0,*h.shape[1:]))
        return self.read(trace) if read else None,h,trace


def migrate_coupled_eye_brain(parent, initial_state, coupling_rank=0,gaze=False):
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
