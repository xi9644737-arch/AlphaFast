"""Native relation action refined by residual-field tangent, not an extra reasoning module."""

import math, torch
from dataclasses import dataclass
import torch.nn as nn
import physical_relation_codec as physical
import time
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
    rank_one_j_flow,
    rank_one_j_endpoint,
    matrix_ball_margin,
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
    channel_valid: torch.Tensor | None = None


class PhysicalObservationPacket:
    """External acquisition boundary: only chosen samples cross to the eye.

    The policy receives positions and valid lengths, never the packet contents.
    Quantization, range and sample cost describe the physical interface, not
    semantic importance. A new source can implement this same contract.
    """
    precision_steps=(.25,.0625,0.)
    precision_costs=(.25,.5,1.)

    def __init__(self,values,lengths,channel_valid=None,per_channel=False,source_data=None):
        if values.ndim!=3 or lengths.shape!=(values.shape[0],):
            raise ValueError('expected B,N,C observations and B valid lengths')
        if values.shape[1]<1 or bool(((lengths<0)|(lengths>values.shape[1])).any()):
            raise ValueError('invalid packet extent')
        self._values=values
        self.per_channel=per_channel
        self.source_data=source_data
        self.channel_valid=(torch.ones_like(values,dtype=torch.bool) if channel_valid is None else channel_valid.bool())
        if self.channel_valid.shape!=values.shape:raise ValueError("physical boundary shape mismatch")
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
        mask=self.channel_valid[row,col]
        selected=selected*mask.to(selected)
        if phase is not None:
            angles=phase.index_select(0,row)
            axis=torch.stack((angles.cos(),angles.sin()),-1)
            pairs=selected.reshape(len(selected),self._values.shape[-1]//2,2)
            selected=((pairs*axis).sum(-1,keepdim=True)*axis).flatten(1)
        selected=selected*mask.to(selected)
        if precision.is_floating_point():
            step=precision.index_select(0,row)[:,None]
        else:step=self._values.new_tensor(self.precision_steps)[precision.index_select(0,row)][:,None]
        rounded=(selected/step.clamp_min(1e-12)).round()*step
        measured=torch.where(step>0,rounded+(selected-selected.detach()),selected)
        pos=self.positions.gather(1,center[:,None])
        relative=(self.positions[row,col]-pos[row,0])[:,None]
        denominator=region.sum(-1).to(self._values.dtype)
        zeros=self._values.new_zeros((len(center),self._values.shape[-1]))
        by_channel=zeros.index_add(0,row,mask.to(zeros)).clamp_min(1) if self.per_channel else denominator.clamp_min(1)[:,None]
        mean=zeros.index_add(0,row,measured)/by_channel
        moment=zeros.index_add(0,row,measured*relative)/by_channel
        physical_precision=(1/(1+4*precision)) if precision.is_floating_point() else self._values.new_tensor(self.precision_costs)[precision]
        cost=denominator*physical_precision
        return PhysicalObservation(mean,moment,pos,region,cost,phase,self.channel_valid)



class PackedPhysicalObservationPacket(PhysicalObservationPacket):
    """Compact storage [batch,device_frame,48], logical positions are pairs.

    Only the specifically requested pairs are gathered. The returned per-lane
    mean and ordered moment are the existing native eye's physical operands.
    The full packed waveform is never presented to the policy.
    """
    lanes=24
    def __init__(self,values,lengths,channel_valid,source_data=None):
        self._values=values
        self.lengths=lengths
        self.frame_lengths=(lengths+self.lanes-1)//self.lanes
        self.channel_valid=channel_valid.bool()
        self.source_data=source_data
        self.per_channel=True
        if values.ndim!=3 or values.shape[-1]!=2*self.lanes or self.channel_valid.shape!=values.shape:
            raise ValueError('invalid compact physical layout')
        if bool(((lengths<0)|(self.frame_lengths>values.shape[1])).any()):
            raise ValueError('invalid pair extent')
        self.index=torch.arange(max(1,int(lengths.max())),device=values.device)[None,:].expand(len(values),-1)
        self.valid=self.index<lengths[:,None]
        self.positions=2*self.index.to(values)/(lengths[:,None]-1).clamp_min(1)-1
    def acquire(self,center,radius,precision,active,phase=None):
        region=((self.index-center[:,None]).abs()<=radius[:,None])&self.valid&active[:,None]
        row,col=region.nonzero(as_tuple=True)
        frame,lane=col//self.lanes,col%self.lanes
        # No value in any unselected lane is read, including for a coarse
        # observation. Bounds and lane coordinates are public physical data.
        pairs=self._values.reshape(len(self._values),-1,self.lanes,2)[row,frame,lane]
        if phase is not None:
            angle=phase[row,lane]
            u=torch.stack((angle.cos(),angle.sin()),-1)
            pairs=(pairs*u).sum(-1,keepdim=True)*u
        if precision.is_floating_point():step=precision[row,None]
        else:step=self._values.new_tensor(self.precision_steps)[precision[row],None]
        rounded=(pairs/step.clamp_min(1e-12)).round()*step
        measured=torch.where(step>0,rounded+(pairs-pairs.detach()),pairs)
        pos=self.positions.gather(1,center[:,None])
        relative=(self.positions[row,col]-pos[row,0])[:,None]
        k=row*self.lanes+lane
        zeros=self._values.new_zeros((len(center)*self.lanes,2))
        counts=zeros[:,0].index_add(0,k,torch.ones_like(k,dtype=zeros.dtype)).clamp_min(1)
        mean=(zeros.index_add(0,k,measured)/counts[:,None]).reshape(len(center),-1)
        moment=(zeros.index_add(0,k,measured*relative)/counts[:,None]).reshape(len(center),-1)
        measured_mask=torch.zeros_like(self.channel_valid)
        measured_mask[row,frame,2*lane]=True;measured_mask[row,frame,2*lane+1]=True
        factor=(1/(1+4*precision)) if precision.is_floating_point() else self._values.new_tensor(self.precision_costs)[precision]
        cost=region.sum(-1).to(zeros)*factor
        return PhysicalObservation(mean,moment,pos,region,cost,phase,measured_mask)
    def frame_region(self,region):
        n=self._values.shape[1]*self.lanes
        return torch.nn.functional.pad(region,(0,n-region.shape[1])).reshape(len(region),-1,self.lanes).any(-1)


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

    @staticmethod
    def exploratory_observation_logits(logits):
        """Training policy uses a centered spread-aware temperature. It
        changes no inference argmax, no observation address availability and
        no state geometry. Learned decisions are sampled with their ACTUAL
        probability, not the old near-deterministic policy probability."""
        mask=torch.isfinite(logits)
        n=mask.sum(-1,keepdim=True).clamp_min(1)
        safe=torch.where(mask,logits,torch.zeros_like(logits))
        mu=safe.sum(-1,keepdim=True)/n
        v=torch.where(mask,(safe-mu).square(),torch.zeros_like(safe)).sum(-1,keepdim=True)/n
        temp=(1+v).sqrt()
        return torch.where(mask,(safe-mu)/temp,logits)

    def adaptive_observe(self,h,packet,lengths,*,sample=False,budget=None,demonstration=None,explore_once=False,persistent=None):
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
        physical_truncated=torch.zeros((B,),device=h.device,dtype=torch.bool)
        numeric_faults=[]
        cursor=torch.zeros(B,device=h.device,dtype=torch.long)
        tensor_mode=h.ndim==5 and hasattr(self,"observation_write")
        evaluation=h
        initial_working=h;h=h if persistent is None else persistent;initial_persistent=h
        other_logps=[]
        def choose(logits,demonstrated=None,sample_choice=None):
            stochastic=sample if sample_choice is None else sample_choice
            actual_logits=self.exploratory_observation_logits(logits) if stochastic else logits
            dist=torch.distributions.Categorical(logits=actual_logits)
            if demonstrated is None:v=dist.sample() if stochastic else logits.argmax(-1)
            else:
                v=torch.as_tensor(demonstrated,dtype=torch.long,device=logits.device).expand(logits.shape[0])
                if bool((~torch.isfinite(logits.gather(1,v[:,None]))).any()):raise ValueError('illegal teacher action')
            return v,dist.log_prob(v) if stochastic else logits[:,0]*0,dist.entropy()
        def continuous(logits,shown,kind,stochastic):
            loc=logits[:,0];spread=torch.nn.functional.softplus(logits[:,1])+1e-3
            d=torch.distributions.Normal(loc,spread)
            raw=d.sample() if stochastic else loc
            if shown is not None:
                # Historical explicitly requested mechanism demonstration only.
                if kind=='extent':v=torch.as_tensor(shown,device=loc.device,dtype=loc.dtype).expand_as(loc)/2
                elif kind=='precision':v=1-torch.as_tensor(shown,device=loc.device,dtype=loc.dtype).expand_as(loc)/2
                else:v=torch.as_tensor(shown,device=loc.device,dtype=loc.dtype).expand_as(loc)+1
                return v,loc*0,loc*0
            v=raw.sigmoid() if kind!='dwell' else torch.nn.functional.softplus(raw)
            return v,d.log_prob(raw) if stochastic else loc*0,d.entropy()
        for tick in range(budget):
            if bool(finished.all()):break
            alive=~finished
            coverage=((visits>0)&valid).sum(-1).to(h.dtype)/lengths.clamp_min(1)
            meta=torch.stack((coverage,cost.log1p(),lengths.to(h.dtype).log1p()/8),-1)
            features=torch.cat((self.observation_features(evaluation if tensor_mode else h),meta),-1)
            raw=self.observation_action(features)
            shown=demonstration[tick] if demonstration is not None and tick<len(demonstration) else {}
            mode,extent,precision,dwell=raw.split(3,-1)
            # No coverage prerequisite for stopping. The policy may learn
            # to stop from real prediction improvement and physical cost.
            sample_mode=sample and (not explore_once or tick==0)
            sample_args=sample and not explore_once
            act,lp,ent=choose(mode,shown.get('mode'),sample_mode);act=torch.where(alive,act,torch.full_like(act,2))
            task_Q=(-mode).sigmoid();observation_Q=torch.nn.functional.softplus(torch.stack((extent[:,2],precision[:,2],dwell[:,2]),-1))
            # Sequential next position is a neutral coordinate prior only;
            # it is independent of whether an address was ever observed.
            prior=pos.gather(1,cursor[:,None])
            safe=valid.clone();safe[:,0]|=~valid.any(-1)
            score,_,_=self.gaze_distribution(evaluation if tensor_mode else h,pos,safe,None if tensor_mode else prior)
            # Every valid physical location, including previously observed
            # locations, remains legal. The decision depends on current state.
            center,loclp,locent=choose(score,shown.get('center'),sample_args)
            if tensor_mode:
                width,wlp,we=continuous(extent,shown.get('width'),'extent',sample_args)
                prec,plp,pe=continuous(precision,shown.get('precision'),'precision',sample_args);prec=.25*prec
                span,dlp,de=continuous(dwell,shown.get('stay'),'dwell',sample_args)
                radius=(width*lengths).round().long().clamp_min(0)
                # A positive observation can consume fractional device time.
                # Numerical device work is capped separately from decisions.
                raw_stay=(span.ceil().long()-1).clamp_min(0)
                stay=raw_stay.clamp_max(max(0,budget-1))
                physical_truncated=physical_truncated|((raw_stay>stay)&(act==0)&alive)
            else:
                width,wlp,we=choose(extent,shown.get('width'));prec,plp,pe=choose(precision,shown.get('precision'));stay,dlp,de=choose(dwell,shown.get('stay'))
                radius=torch.where(width==0,0,torch.where(width==1,(lengths//4).clamp_min(1),lengths));span=(stay+1).to(h.dtype)
            looking=(act==0)&alive
            thinking=(act==1)&alive
            angle=self.next_observation_phase(h)
            region=torch.zeros_like(valid)
            acquired_cost=h.new_zeros(B)
            stepstate=h;evalstate=evaluation;gate=h.new_zeros((B,a));measurement=[];wlp_sum=h.new_zeros(B)
            maximum=int(stay[looking].max())+1 if tensor_mode and bool(looking.any()) else 3
            for j in range(maximum):
                participating=looking&(stay>=j)
                dt=(span-j).clamp(min=0.,max=1.) if tensor_mode else torch.ones_like(span)
                if not bool(participating.any()):break
                # Dwell is physical resampling. The evolving brain can change
                # the angle between measurements of the same region.
                angle=self.next_observation_phase(evalstate,duration=dt[:,None]) if tensor_mode else self.next_observation_phase(stepstate)
                acquired=source.acquire(center,radius,prec,participating,angle)
                region=region|acquired.region;acquired_cost=acquired_cost+acquired.sample_cost*dt
                observation=acquired.mean+self.observation_moment(acquired.ordered_moment)
                observation=observation+self.position_effect(torch.cat((acquired.position,lengths.to(h.dtype).log1p()[:,None]),1))
                if hasattr(self,'observation_write'):
                    try:
                        updated,g,ev=self.observation_write(stepstate,observation,sample=sample_args,evaluation_context=evalstate,duration=dt) if tensor_mode else self.observation_write(stepstate,observation,sample=sample)
                    except FloatingPointError as exc:
                        if not tensor_mode:raise
                        numeric_faults.append(dict(tick=tick,event='observation',reason=str(exc)))
                        physical_truncated=physical_truncated|participating
                        break
                    measurement.append(dict(**ev,active=participating,physical_mean=acquired.mean.detach(),physical_moment=acquired.ordered_moment.detach(),
                        physical_position=acquired.position.detach(),physical_region=(source.frame_region(acquired.region) if isinstance(source,PackedPhysicalObservationPacket) else acquired.region).detach(),physical_logical_region=acquired.region.detach(),physical_phase=angle.detach(),
                        physical_channel_valid=acquired.channel_valid,per_channel=source.per_channel,actual_duration=dt.detach(),
                        actual_center=center.detach(),actual_radius=radius.detach(),actual_precision=prec.detach(),
                        prior_persistent=stepstate,prior_state=evalstate if tensor_mode else stepstate,post_state=updated))
                    wlp_sum=wlp_sum+ev['write_logp']*participating*int(sample_args)
                else:updated,g=self.advance_with_gate(stepstate,observation)
                updated=self.with_observation_phase(updated,angle+self.observation_phase_feedback(observation)*dt[:,None])
                mask=participating.reshape(B,*([1]*(h.ndim-1)))
                stepstate=torch.where(mask,updated,stepstate)
                if tensor_mode:
                    evaluated=self.with_observation_phase(ev["evaluated_state"],angle+self.observation_phase_feedback(observation)*dt[:,None])
                    evalstate=torch.where(mask,evaluated,evalstate)
                gate=torch.where(participating[:,None],g,gate)
            think_written=torch.zeros(B,device=h.device,dtype=torch.bool);think_completed=torch.zeros_like(think_written);think_score=h.new_zeros(B);think_seconds=0.
            if bool(thinking.any()):
                try:
                    started=time.perf_counter();internally=self.think(evalstate,amplitude=span) if tensor_mode else self.think(h)
                    think_seconds=time.perf_counter()-started;think_completed=thinking
                except FloatingPointError as exc:
                    if not tensor_mode:raise
                    numeric_faults.append(dict(tick=tick,event='internal',reason=str(exc)))
                    physical_truncated=physical_truncated|thinking
                else:
                    if tensor_mode:
                        write_logit=self.brain_write(torch.cat((self.brain_only_features(internally),h.new_zeros(B,48),h.new_zeros(B,1)),-1)).squeeze(-1)
                        write=torch.bernoulli(write_logit.sigmoid()).bool() if sample_args else write_logit>0
                        think_written=write&thinking
                        think_score=torch.nn.functional.logsigmoid(torch.where(write,write_logit,-write_logit))*thinking*int(sample_args)
                        stepstate=torch.where(think_written.reshape(B,1,1,1,1),internally,stepstate)
                        evalstate=torch.where(thinking.reshape(B,1,1,1,1),internally,evalstate)
                    else:stepstate=torch.where(thinking.reshape(B,*([1]*(h.ndim-1))),internally,stepstate)
            h=stepstate
            evaluation=evalstate if tensor_mode else h
            visits=visits+region.to(visits.dtype)
            cursor=torch.where(looking,(center+1).remainder(lengths.clamp_min(1)),cursor)
            physical=acquired_cost+thinking.to(h.dtype)*span
            cost=cost+physical
            other_score=(wlp_sum+think_score+looking.to(lp.dtype)*(loclp+wlp+plp+dlp)+thinking.to(lp.dtype)*dlp*int(tensor_mode))*alive
            other_logps.append(other_score);logps.append(lp*alive+other_score)
            gates.append(gate);trace.append(h)
            actions.append(dict(working_state=evaluation,persistent_state=h,measurements=measurement,mode=act,position=center,radius=radius,width=width,precision=prec,dwell=span,features=features,region=region,phase=angle,physical_cost=physical,look=looking,alive=alive,mode_logits=mode,task_Q=task_Q,observation_Q=observation_Q,mode_sampled=sample_mode,think_written=think_written,think_completed=think_completed,think_seconds=think_seconds,entropy=(ent+looking*(locent+we+pe+de))*alive))
            finished=finished|((act==2)&alive)|physical_truncated
        states=torch.stack(trace,1) if trace else h[:,None][:,:0]
        return dict(state=evaluation if tensor_mode else h,persistent_state=h,trace=states,actions=actions,logp=logps,cost=cost,visits=visits,finished=finished&~physical_truncated,gates=gates,physical_channel_valid=source.channel_valid,interrupted=~finished|physical_truncated,physical_truncated=physical_truncated,numeric_faults=numeric_faults,other_logp=other_logps,initial_working=initial_working,initial_persistent=initial_persistent,source_data=source.source_data,source_values=source._values.detach(),source_lengths=lengths,source_per_channel=source.per_channel,source_packed=isinstance(source,PackedPhysicalObservationPacket),source_version=getattr(source,'codec_version',None),source_frame_lengths=getattr(source,'frame_lengths',lengths),encoding_seconds=getattr(source,'encoding_seconds',0.))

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

        # All plasticity here belongs to the brain. The peripheral transducer
        # below has no parameters. It accepts an entire physical waveform.
        self.brain_write=nn.Linear(r+a+1,1)
        self.view_uncertainty=nn.Linear(r,a)
        self.intent_drive=nn.Linear(r+6,a,bias=False)
        self.physical_codec=physical.PhysicalRelationCodec()
        self.brain_motor=tparam(2*physical.HARDWARE,360,2,2,2)
        self.brain_motor_bias=nn.Parameter(torch.zeros(2*physical.HARDWARE))
        self.motor_logscale=nn.Parameter(torch.tensor(-1.5))
        self.brain_risk=tparam(1,360,2,2,2)
        self.brain_risk_bias=nn.Parameter(torch.zeros(()))
        self.brain_continue=nn.Linear(r,1)
        # No prior evidence that extra unobserved computing improves the
        # outcome; zero estimated advantage is not a mandatory depth.
        nn.init.zeros_(self.brain_continue.weight);nn.init.zeros_(self.brain_continue.bias)
        self.brain_duration=nn.Linear(r,1)
        self.eye_decay=nn.Linear(r,1)
        nn.init.zeros_(self.eye_decay.weight);nn.init.zeros_(self.eye_decay.bias)
        # Efference of the actual ordered signal, not words or semantic labels.
        self.motor_return=nn.Linear(48,a,bias=False)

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
        return self.with_observation_phase(h[...,None,None,None]*self.tensor_unit,h.new_zeros((len(h),24)))

    def tensor_features(self,h):
        return torch.einsum('bixyz,rixyz->br',h,self.tensor_feedback)

    def brain_projection(self,h):
        return torch.einsum('...ixyz,xyz->...i',h,self.tensor_brain_read)

    def observation_phase(self,h):
        x=h[:,:24,1,1,1];y=h[:,:24,1,1,0]
        # atan2 at a legacy zero pair is not an active trainable angular derivative.
        zero=(x.square()+y.square())<1e-18
        return torch.atan2(torch.where(zero,torch.zeros_like(y),y),torch.where(zero,torch.ones_like(x),x))

    def with_observation_phase(self,h,angle):
        out=h.clone()
        out[:,:24,1,1,1]=angle.cos();out[:,:24,1,1,0]=angle.sin()
        return out

    def next_observation_phase(self,h,duration=1.):
        return self.observation_phase(h)+self.observation_phase_step(self.observation_features(h))*duration

    def receive_eye(self,h,o,duration=1.,evaluation_context=None):
        if h.shape[1:]!=(480,2,2,2):raise ValueError('multimode candidate needs a 480-position tensor field')
        context=h if evaluation_context is None else evaluation_context
        f=self.tensor_features(context)
        v=torch.einsum('bo,ioxyz->bixyz',o,self.tensor_eye_input)+torch.einsum('br,irxyz->bixyz',f,self.tensor_eye_feedback)
        span=torch.as_tensor(duration,device=h.device,dtype=h.dtype)
        if span.ndim==0:span=span.expand(len(h))
        alpha=-torch.expm1(-span[:,None]*torch.nn.functional.softplus(self.eye_decay(f)))
        e=(1-alpha[:,:,None,None,None])*h[:,:120]+2*alpha[:,:,None,None,None]*v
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
        # Preserve the previously selected endpoint semantics while the
        # full legal J matrix domain is independently checked by the caller.
        return rank_one_j_endpoint(X,target,b,rate,self.residual_transport_strength)

    def couple_brain(self,h,transfer=None,*,internal=False,time_scale=None,endogenous=None):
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
        if endogenous is not None:
            if not internal or endogenous.shape!=observed.shape:raise ValueError('invalid endogenous action')
            observed=observed+endogenous
        z=self.interaction(scalar[:,120:440],observed+self.extra_transfer(scalar[:,440:]))
        z=z/(1+z.square().mean(-1,keepdim=True)).sqrt();ar,br=z.split((40,8),-1)
        active=h if not internal else torch.cat((torch.zeros_like(eye),h[:,120:]),1)
        if not internal or endogenous is not None:
            # No mean-gate bypass: changing any blocked message coordinate or
            # a private eye direction in the readout kernel cannot affect this
            # brain step at fixed transmitted message and fixed brain state.
            delivered_eye=torch.einsum('bo,ioxyz->bixyz',observed,self.tensor_eye_input)
            active=torch.cat((delivered_eye,h[:,120:]),1)
        features=self.tensor_features(active)
        ar=torch.cat((ar,ar.new_zeros((ar.shape[0],5))),-1)
        left=ar[:,:,None]*self.tensor_unit[:,0,0]+torch.einsum('br,ira->bia',features,self.tensor_target)
        right=br[:,:,None,None]*self.tensor_unit[0]+torch.einsum('br,irxy->bixy',features,self.tensor_phase)
        phase=unit(right.tanh().reshape(-1,32));rate=self.tensor_exposure(features).sigmoid()*self.duration.tanh().abs()
        if internal or time_scale is not None:
            scale=torch.as_tensor(1. if time_scale is None else time_scale,device=h.device,dtype=h.dtype)
            if scale.ndim==0:scale=scale.expand(len(h))
            scale=scale.reshape(len(h),1).clamp_min(0.)
            rate=rate*scale
        blocks=[]
        for start,rows in ((0,20),(20,20),(40,5)):
            source=(b0[:,start*8:(start+rows)*8] if start<40 else extra)
            X=self.unfold_tensor(source,rows)
            if not bool(torch.isfinite(X).all()):raise FloatingPointError('nonfinite native matrix')
            with torch.no_grad():
                gram=torch.eye(32,device=X.device,dtype=X.dtype)-X.transpose(-1,-2)@X
                if bool((torch.linalg.cholesky_ex(gram).info!=0).any()):raise FloatingPointError('native initial matrix outside open J domain')
            target=left[:,start:start+rows].tanh().reshape(-1,rows*2)/math.sqrt(rows)
            blocks.append(self.tensor_open(X,target,phase,rate))
        # Existing coupled right action on the actual extended matrices, not
        # eight separate scalar slices. The extra relation shares all modes.
        pair=torch.stack(blocks[:2],1)
        if internal or time_scale is not None:
            # The closed right action also needs a zero-time identity.
            # Cayley generator of the existing polar rotation: the same
            # rotation at unit time, a norm-preserving varied-time action.
            _,R,*_=local_reorganize(pair,details=True,reference_scale=1.)
            I=torch.eye(R.shape[-1],device=R.device,dtype=R.dtype)
            omega=torch.linalg.solve((R+I).transpose(-1,-2),(R-I).transpose(-1,-2)).transpose(-1,-2)
            omega=.5*(omega-omega.transpose(-1,-2))
            pulse=scale[:,None,:,None]*omega
            rotation=torch.linalg.solve(I-pulse,I+pulse)
            closed=pair@rotation
        else:closed=local_reorganize(pair,reference_scale=1.)
        out=torch.cat((eye,self.fold_tensor(closed[:,0],20),self.fold_tensor(closed[:,1],20),self.fold_tensor(blocks[2],5)),1)
        with torch.no_grad():
            for M in (closed[:,0],closed[:,1],blocks[2]):
                gram=torch.eye(32,device=M.device,dtype=M.dtype)-M.transpose(-1,-2)@M
                if bool((torch.linalg.cholesky_ex(gram).info!=0).any()):raise FloatingPointError('finite precision reached native matrix domain boundary')
        return out,transfer,result

    def observation_write(self,h,o,*,transfer=None,sample=False,replay_write=None,evaluation_context=None,duration=1.):
        # Forecast precedes observation. It is a learned next physical reading,
        # not the internal projection mismatch in tensor_open.
        context=h if evaluation_context is None else evaluation_context
        predicted=self.predict_observation(context)
        sigma=torch.nn.functional.softplus(self.view_uncertainty(self.brain_only_features(context)))+1.
        innovation=o.detach()-predicted
        surprise=(sigma.log()+.5*(innovation/sigma).square()).mean(-1,keepdim=True)
        seen=self.receive_eye(h,o,duration=duration,evaluation_context=context)
        decision_context=torch.cat((seen[:,:120],context[:,120:]),1)
        gate=self.transmission(decision_context) if transfer is None else torch.as_tensor(transfer,device=h.device,dtype=h.dtype)
        message=self.eye_result(seen)*gate
        # The message can be computed/received without a durable write. Only
        # gated data (including its mismatch), never private raw eye content,
        # is supplied to the brain's write decision.
        delivered_error=(message-predicted*gate).square().mean(-1,keepdim=True)
        logit=self.brain_write(torch.cat((self.brain_only_features(decision_context),message,delivered_error),-1))
        # A learned zero-write action remains physically possible. Whole
        # demonstration error provides dense policy credit even before any
        # complete expression succeeds.
        write=torch.bernoulli(logit.sigmoid()).bool() if sample else logit>0
        if replay_write is not None:
            # Only a stored actually executed choice, for differentiating
            # that historical branch. Never used in autonomous inference.
            write=torch.as_tensor(replay_write,device=h.device,dtype=torch.bool).reshape_as(logit)
        span=torch.as_tensor(duration,device=h.device,dtype=h.dtype)
        if span.ndim==0:span=span.expand(len(h))
        exposure=torch.nn.functional.softplus(logit)*span[:,None]
        # A temporary brain calculation receives the SELECTED eye message
        # even when persistent write is declined. No extra model, parameters,
        # state allocation in H, or access to raw unselected external data.
        eval_input=torch.cat((seen[:,:120],context[:,120:]),1)
        evaluated=self.couple_brain(eval_input,gate,internal=False,time_scale=exposure)[0]
        t=exposure*write
        updated=torch.where(write.reshape(len(h),1,1,1,1),evaluated,seen)
        return updated,gate,dict(received=message,innovation=innovation,surprise=surprise,
                                 evaluated_state=evaluated,observed_signal=o.detach(),write=write.squeeze(1),exposure=t.squeeze(1),
                                 write_logp=torch.nn.functional.logsigmoid(torch.where(write,logit,-logit)).squeeze(1))

    def observe_single(self,h,o):
        # Even an externally supplied singleton is an available observation,
        # never an instruction to read it. It can be skipped or revisited.
        return self.adaptive_observe(h,o[:,None],torch.ones(len(h),device=h.device,dtype=torch.long))['state']

    def advance_with_gate(self,h,o,amplitude=None):
        return self.observation_write(h,o,transfer=amplitude)[:2]

    def think(self,h,amplitude=1.):
        # Internal time is independent of the eye-to-brain transfer gate.
        span=torch.as_tensor(amplitude,device=h.device,dtype=h.dtype).clamp_min(0)
        if not bool((span>0).any()):return h
        # Embedded step-doubling for genuinely state-dependent local fields.
        # Tolerance is numerical (relative norm), never a thinking criterion.
        def integrate(state,time,depth=0):
            try:
                full=self.couple_brain(state,internal=True,time_scale=time)[0]
                half=self.couple_brain(state,internal=True,time_scale=time/2)[0]
                refined=self.couple_brain(half,internal=True,time_scale=time/2)[0]
                error=(refined-full).detach().flatten(1).norm(dim=1)/(1+refined.detach().flatten(1).norm(dim=1))
                if bool((error<=.005).all()):return refined
            except FloatingPointError:
                if depth==6:raise
            if depth==6:raise FloatingPointError('numeric integration budget exhausted; not an autonomous stop')
            left=integrate(state,time/2,depth+1)
            return integrate(left,time/2,depth+1)
        return integrate(h,span)

    def observation_value_loss(self,episode,*,task_loss,physical_loss=None,deterministic_continuation=True):
        # Values correspond to the physically selected mode and actual return;
        # never supervise an unexecuted alternative as if it happened.
        terms=[]
        for r in episode['actions']:
            alive=r['alive'];mode=r['mode']
            # Q^greedy only on fully deterministic continuation experiences
            # (or the first actually exploratory decision and greedy remainder).
            if not deterministic_continuation:continue
            task=r['task_Q'].gather(1,mode[:,None]).squeeze(1)
            row=(task-task.new_tensor(task_loss)).square()
            if physical_loss is not None:
                obs=r['observation_Q'].gather(1,mode[:,None]).squeeze(1)
                row=row+(obs-obs.new_tensor(physical_loss)).square()
            if bool(alive.any()):terms.append(row[alive].mean())
        return torch.stack(terms).mean() if terms else episode['state'].sum()*0

    def actual_task_observation_credit(self,episode,*,loss,prior):
        # Direct actual return calibrates the mode Q. The sampled physical
        # coordinates/range/precision/time/actual write are credited once.
        score=episode.get('other_logp',[])
        if not score:return episode['state'].sum()*0
        return ((episode['state'].new_tensor(loss-prior))*torch.stack(score).sum(0)).mean()

    def predict_observation(self,h):
        return self.future_readout(self.brain_projection(h)[:,120:])

    def forecast_physical_field(self,h,positions):
        """Same brain/future_readout predicts a whole physical field at
        available coordinates. No new head or assigned semantic dimensions.
        At position zero the map equals the existing numerical forecast.
        The independent phase carriers expose all tensor components.
        """
        if positions.ndim!=1:raise ValueError('expected physical coordinates')
        x=h[:,120:].reshape(len(h),360,4,2)
        w=self.tensor_brain_read.reshape(4,2)
        # The physical phase basis indexes locations, never task meaning.
        j=torch.arange(1440,device=h.device,dtype=h.dtype).reshape(360,4)
        freq=math.pi*torch.exp(-math.log(1024.)*j/1439.)
        phase=positions.to(h)[:,None,None]*freq
        c,d=phase.cos(),phase.sin()
        p=x[...,0]*w[:,0]+x[...,1]*w[:,1]
        q=x[...,0]*w[:,1]-x[...,1]*w[:,0]
        f=torch.einsum('lsk,bsk->bls',c,p)+torch.einsum('lsk,bsk->bls',d,q)
        return self.future_readout(f)

    @staticmethod
    def actual_measurements(episode):
        for step in episode['actions']:
            for m in step.get('measurements',()):
                if bool(m['active'].any()):yield m

    def predict_measured_region(self,state,region,phase,channel_valid=None,per_channel=False):
        positions=torch.arange(region.shape[1],device=state.device,dtype=state.dtype)
        p=self.forecast_physical_field(state,positions).reshape(len(state),len(positions),24,2)
        if channel_valid is not None:p=p*channel_valid.reshape_as(p).to(p)
        u=torch.stack((phase.cos(),phase.sin()),-1)
        y=((p*u[:,None]).sum(-1,keepdim=True)*u[:,None]).flatten(2)
        if channel_valid is not None:y=y*channel_valid.to(y)
        divisor=(region[:,:,None]&channel_valid).sum(1).clamp_min(1) if per_channel and channel_valid is not None else region.sum(1).clamp_min(1)[:,None]
        return (y*region[:,:,None]).sum(1)/divisor

    def conditional_evidence_record(self,m):
        target=m['physical_mean'].detach()
        region=m['physical_region'];phase=m['physical_phase']
        channel_valid=m.get("physical_channel_valid")
        before=self.predict_measured_region(m['prior_state'],region,phase,channel_valid,m.get("per_channel",False))
        after=self.predict_measured_region(m['evaluated_state'],region,phase,channel_valid,m.get("per_channel",False))
        retained=self.predict_measured_region(m['post_state'],region,phase,channel_valid,m.get("per_channel",False))
        mask=m['active']
        observed_channels=(region[:,:,None]&channel_valid).any(1) if channel_valid is not None else torch.ones_like(target,dtype=torch.bool)
        def masked_error(pred):return ((pred-target).square()*observed_channels).sum(-1)/observed_channels.sum(-1).clamp_min(1)
        scale=1+(target.square()*observed_channels).sum(-1)/observed_channels.sum(-1).clamp_min(1)
        # Only real acquired evidence teaches the conditional operation,
        # not an unconditional guess from the initial state. The prior is a
        # fixed baseline here, not a parameter to worsen for extra reward.
        cost=(masked_error(after)/scale)[mask]
        hold=(masked_error(retained)/scale)[mask & m['write']]
        direct=cost.mean()+(hold.mean() if hold.numel() else cost.mean()*0.)
        prior=(masked_error(before)/scale)[mask]
        return dict(loss=direct,prior=prior.detach(),posterior=cost,source=mask.nonzero().flatten(),
                    actual=target[mask],predicted=after[mask],scale=scale[mask],physical_mask=observed_channels[mask])

    def verified_acquisition_loss(self,initial,episode,external_packet,lengths):
        """After actual attempt, score independently disclosed external field.
        Zero reads may teach actual policy/communication outcome, but must
        never train the conditional observation operation to an average image.
        Every acquired signal supplies a dense actual conditional target even
        if the brain declined durable storage.
        """
        values=external_packet.detach();positions=torch.arange(values.shape[1],device=values.device,dtype=values.dtype)
        valid=positions[None,:]<episode.get('source_frame_lengths',lengths)[:,None]
        channel_valid=episode.get("physical_channel_valid",torch.ones_like(values,dtype=torch.bool))
        physical_mask=valid[:,:,None]&channel_valid
        scale=1+(values.square()*physical_mask).sum((1,2))/physical_mask.sum((1,2)).clamp_min(1)
        def full_scores(h):
            pred=self.forecast_physical_field(h,positions)
            return (((pred-values).square()*physical_mask).sum((1,2))/physical_mask.sum((1,2)).clamp_min(1))/scale
        prior=full_scores(initial);terminal=full_scores(episode['state'])
        rows=[self.conditional_evidence_record(m) for m in self.actual_measurements(episode)]
        zero=terminal.sum()*0.
        direct=torch.stack([r['loss'] for r in rows]).mean() if rows else zero
        observed=int(sum(len(r['actual']) for r in rows))
        # Actual conditional evidence benefit supplements downstream score.
        # Credit is an estimate of acquired signal predictability at fixed
        # observed region, not a reward for the number of reads.
        local_gain=prior.detach().new_zeros(len(initial));counts=local_gain.clone()
        for r in rows:
            local_gain=local_gain.index_add(0,r['source'],r['prior']-r['posterior'].detach())
            counts=counts.index_add(0,r['source'],torch.ones_like(r['prior']))
        local_gain=local_gain/counts.clamp_min(1)
        information=local_gain.mean()
        # Actual prediction improvement on selected physical directions is
        # a learning outcome in its own right. Average, not a per-look bonus.
        # Whole-field effect remains a separate end-to-end observation score.
        credit=(((terminal-prior).detach()-local_gain)*torch.stack(episode.get('other_logp',episode['logp'])).sum(0)).mean() if episode.get('other_logp',episode['logp']) else zero
        return dict(loss=direct,whole_loss=terminal.mean(),local_loss=direct,
                    prior=prior,terminal=terminal,credit=credit,information=information,
                    observed=observed,evidence=rows)

    @staticmethod
    def physical_distinction_loss(records):
        if not records:raise ValueError('empty physical teaching group')
        zero=records[0]['loss']*0.;real=[]
        for record in records:
            for r in record['evidence']:
                real.extend(zip(r['actual'],r['predicted'],r.get('physical_mask',torch.ones_like(r['actual'],dtype=torch.bool))))
        pairs=[]
        for i,(a,p,ma) in enumerate(real):
            for b,q,mb in real[:i]:
                mask=ma&mb;d=(a-b)[mask]
                if d.numel() and bool((d!=0).any()):pairs.append(((p-q)[mask]-d).square().mean()/(1+d.square().mean()))
        return torch.stack(pairs).mean() if pairs else zero

    def evidence_support(self,episodes):
        """Counts actually acquired independent sources, not display count.
        No control decisions are altered by this curriculum accounting."""
        vectors=[];sources=0
        for episode in episodes:
            rows=list(self.actual_measurements(episode))
            if not rows:continue
            # Courses pass one independent world per episode; repeated
            # looks in that world do not create independent sources.
            sources+=int(torch.stack([r['active'] for r in rows]).any(0).sum())
            for r in rows:vectors.append(r['physical_mean'][r['active']].detach())
        if not vectors:return dict(sources=0,measurements=0,distinct_rank=0)
        x=torch.cat(vectors);rank=int(torch.linalg.matrix_rank(x-x.mean(0)))
        return dict(sources=sources,measurements=len(x),distinct_rank=rank)

    def replay_actual_episode(self,episode,*,initial=None,persistent_initial=None,reencode_candidate=False):
        persistent=episode['initial_persistent'].detach() if persistent_initial is None else persistent_initial
        evaluation=episode['initial_working'].detach() if initial is None else initial
        if reencode_candidate and episode.get('source_data') is not None:
            # Candidate replay is a fresh physical presentation of the
            # previous *actual* source under the candidate representation.
            # Preserve actual measurement coordinates, not old cached H.
            source=self.physical_source_packet(episode['source_data'],evaluation)
            if not torch.equal(source.lengths,episode['source_lengths']):raise ValueError('changed physical extent requires actual new acquisition')
        elif episode.get('source_packed'):source=PackedPhysicalObservationPacket(episode['source_values'],episode['source_lengths'],episode['physical_channel_valid'])
        else:source=PhysicalObservationPacket(episode['source_values'],episode['source_lengths'],episode['physical_channel_valid'],per_channel=episode['source_per_channel'])
        measurements=[];risks=[];visits=torch.zeros_like(source.index);cost=evaluation.new_zeros(len(evaluation))
        for r in episode['actions']:
            coverage=((visits>0)&source.valid).sum(-1).to(evaluation.dtype)/source.lengths.clamp_min(1)
            meta=torch.stack((coverage,cost.log1p(),source.lengths.to(evaluation.dtype).log1p()/8),-1)
            z=self.observation_action(torch.cat((self.observation_features(evaluation),meta),-1))
            mode,extent,precision,dwell=z.split(3,-1)
            risks.append(dict(task_Q=(-mode).sigmoid(),observation_Q=torch.nn.functional.softplus(torch.stack((extent[:,2],precision[:,2],dwell[:,2]),-1)),mode=r['mode'],alive=r['alive']))
            for m in r['measurements']:
                active=m['active'];dt=m['actual_duration'];angle=m['physical_phase']
                acquired=source.acquire(m['actual_center'],m['actual_radius'],m['actual_precision'],active,angle)
                obs=acquired.mean+self.observation_moment(acquired.ordered_moment)+self.position_effect(torch.cat((acquired.position,source.lengths.to(evaluation.dtype).log1p()[:,None]),1))
                updated,gate,ev=self.observation_write(persistent,obs,evaluation_context=evaluation,duration=dt,replay_write=m['write'])
                actual_angle=angle+self.observation_phase_feedback(obs)*dt[:,None]
                mask=active.reshape(len(active),1,1,1,1)
                predicted=ev['evaluated_state']
                measurements.append(dict(**ev,active=active,physical_mean=acquired.mean.detach(),physical_region=(source.frame_region(acquired.region) if isinstance(source,PackedPhysicalObservationPacket) else acquired.region),physical_logical_region=acquired.region,physical_phase=angle,
                    physical_channel_valid=acquired.channel_valid,per_channel=source.per_channel,prior_state=evaluation,post_state=updated))
                persistent=torch.where(mask,self.with_observation_phase(updated,actual_angle),persistent)
                evaluation=torch.where(mask,self.with_observation_phase(predicted,actual_angle),evaluation)
            thinking=r.get('think_completed',(r['mode']==1)&r['alive'])
            if bool(thinking.any()):
                nxt=self.think(evaluation,r['dwell'])
                evaluation=torch.where(thinking.reshape(len(thinking),1,1,1,1),nxt,evaluation)
                persistent=torch.where(r['think_written'].reshape(len(thinking),1,1,1,1),nxt,persistent)
            visits=visits+r['region'].to(visits.dtype);cost=cost+r['physical_cost']
        return dict(state=evaluation,persistent_state=persistent,measurements=measurements,actions=risks)

    def verified_evidence_replay(self,episodes):
        rows=[]
        for ep in episodes:
            replay=self.replay_actual_episode(ep,reencode_candidate=True)
            rows.extend(self.conditional_evidence_record(m) for m in replay['measurements'] if bool(m['active'].any()))
        if not rows:raise ValueError('no actually acquired evidence for finite replay')
        absolute=torch.stack([r['posterior'].mean() for r in rows]).mean()
        group=dict(loss=absolute,evidence=rows)
        diff=self.physical_distinction_loss([group])
        return torch.stack((absolute,diff))

    @torch.no_grad()
    def recovered_source_from_actual_observations(self,episode,index=0):
        """Teacher-side audit only. Invert actual measured local signals
        where physically distinguishable; never add these recovered bytes to H.
        Each selected lane must correspond to one specific physical pair.
        """
        if episode.get('source_data') is None:return None
        n=int(episode['source_lengths'][index]);observations=[[] for _ in range(n)]
        if not n:return None
        for r in self.actual_measurements(episode):
            if not bool(r['active'][index]):continue
            reg=r.get('physical_logical_region',r['physical_region'])[index]
            for lane in range(24):
                positions=reg.nonzero().flatten()
                positions=positions[positions.remainder(24)==lane]
                if len(positions)!=1:continue
                j=int(positions[0]);phi=r['physical_phase'][index,lane]
                meas=r['physical_mean'][index,2*lane:2*lane+2]
                prec=r['actual_precision'][index]
                delta=float(prec) if prec.is_floating_point() else PhysicalObservationPacket.precision_steps[int(prec)]
                observations[j].append((phi,meas,delta))
        if any(not x for x in observations):return None
        like=episode['state'];levels=(2*torch.arange(self.physical_codec.q,device=like.device,dtype=like.dtype)/(self.physical_codec.q-1)-1)
        x,y=torch.meshgrid(levels,levels,indexing='ij');v=torch.stack((x.flatten(),y.flatten()),-1)
        angles=self.physical_codec.angles(n,v);restored=[]
        for j,rows in enumerate(observations):
            c,s=angles[j].cos(),angles[j].sin()
            candidates=self.physical_codec.amplitude(v)*torch.stack((c*v[:,0]-s*v[:,1],s*v[:,0]+c*v[:,1]),-1)
            allowed=torch.ones(len(v),device=like.device,dtype=torch.bool)
            for phi,meas,delta in rows:
                u=torch.stack((phi.cos(),phi.sin()))
                predicted=(candidates@u)[:,None]*u
                allowed&=((predicted-meas).abs()<=delta/2+2e-6).all(-1)
            if int(allowed.sum())!=1:return None
            restored.append(candidates[allowed][0])
        try:return self.physical_codec.decode(torch.stack(restored),2*n,physical.source_pack(episode['source_data'][index],like.device,self.physical_codec.m)[1])
        except (ValueError,UnicodeError):return None

    def brain_only_features(self,h):
        return torch.einsum('bixyz,rixyz->br',h[:,120:],self.tensor_feedback[:,120:])

    def form_expression_intent(self,h):
        """Native prelinguistic act. No text, vocabulary, output limit,
        listener response or word candidates are inputs to this transition."""
        world,goal=self.world_intent_prediction(h)
        other=self.predict_participant_intention(h)
        f=self.brain_only_features(h)
        # Eye's most recent selectively delivered result is available as a
        # transient operand even if the earlier persistent write was declined.
        delivered=self.transmission(h)*self.eye_result(h)
        drive=self.intent_drive(torch.cat((f,world,goal,other),-1))+delivered
        span=torch.nn.functional.softplus(self.brain_duration(f))
        intent=self.couple_brain(h,internal=True,time_scale=span,endogenous=drive)[0]
        return intent,world,goal,other

    def physical_source_packet(self,sources,like):
        start=time.perf_counter();values,lengths,mask=self.physical_codec.field(sources,like)
        packet=PackedPhysicalObservationPacket(values,lengths,mask,source_data=list(sources))
        packet.codec_version=int(self.physical_codec.version_counter)
        packet.encoding_seconds=time.perf_counter()-start
        return packet

    def physical_text_packet(self,texts,like):
        packet=self.physical_source_packet(texts,like)
        return packet._values,packet.lengths

    def observe_text(self,h,texts,*,sample=False,budget=None,explore_once=False,persistent=None):
        packet=self.physical_source_packet(texts,h)
        return self.adaptive_observe(h,packet,packet.lengths,sample=sample,budget=budget,explore_once=explore_once,persistent=persistent)

    def observe_source(self,h,sources,*,sample=False,budget=None,explore_once=False,persistent=None):
        return self.observe_text(h,sources,sample=sample,budget=budget,explore_once=explore_once,persistent=persistent)

    def motor_signal(self,intent,slots):
        """Render the brain's intended outgoing field simultaneously at physical
        offsets. Each carrier mixes two tensor components. No previous symbol,
        token distribution or writable language state is visible here."""
        if slots<1:raise ValueError('a positive physical capacity is required')
        x=intent[:,120:].reshape(len(intent),1440,2)
        w=self.brain_motor.reshape(2*physical.HARDWARE,1440,2)
        j=torch.arange(1440,device=x.device,dtype=x.dtype)
        freq=math.pi*torch.exp(-math.log(1024.)*(j/1439.))
        phase=torch.arange(slots,device=x.device,dtype=x.dtype)[:,None]*freq
        c,d=phase.cos(),phase.sin()
        p=x[:,:,0,None]*w[:, :,0].T+x[:,:,1,None]*w[:,:,1].T
        q=x[:,:,0,None]*w[:,:,1].T-x[:,:,1,None]*w[:,:,0].T
        return torch.einsum('lk,bko->blo',c,p)+torch.einsum('lk,bko->blo',d,q)+self.brain_motor_bias

    def motor_target(self,text,like):
        return self.physical_codec.encode(text)[0].flatten().to(like)

    def demonstration_packet(self,text,like):
        return self.physical_codec.packet(text)

    def transduce_motor(self,wave):
        return self.physical_codec.transduce(wave)

    def choose_expression_packet(self,root,intent,signal,*,sample=False):
        # Nonempty is conditional on the ONE actual execution decision,
        # not an instruction to intervene. All boundaries and real values
        # are produced in parallel from J, before sending any physical data.
        cont=signal[:,:physical.HARDWARE].flatten()
        loc=signal[:,physical.HARDWARE:].flatten()
        m=self.physical_codec.m
        # Boundary logits live on physical complete-byte extents. The
        # brain chooses an entire finite drive and byte extent simultaneously;
        # no value or symbol is decoded to choose continuation.
        nbytes=0
        while physical.physical_length(nbytes+1,m)<=len(loc):nbytes+=1
        if not nbytes:raise ValueError('device capacity cannot hold one physical source byte')
        ext=[physical.physical_length(i,m) for i in range(1,nbytes+1)]
        indices=torch.tensor([n-1 for n in ext],device=loc.device)
        c=cont.index_select(0,indices)
        if sample:
            present=torch.bernoulli(c.sigmoid()).bool()
            scale=torch.nn.functional.softplus(self.motor_logscale)+1e-4
            dist=torch.distributions.Normal(loc,scale);raw=dist.sample()
        else:present=c>0;raw=loc
        # Conditional nonempty proposal; a stop after byte k has probability
        # prod_{j<k}P(continue_j)*(1-P(continue_k)).
        stops=(~present).nonzero().flatten()
        k=int(stops[0])+1 if len(stops) else nbytes
        ended=bool(len(stops));n=ext[k-1]
        values=raw[:n].tanh()
        rate=1+c[:-1].sigmoid().cumprod(0).sum()
        score=[]
        if sample:
            score.append(-torch.nn.functional.binary_cross_entropy_with_logits(c[:k],present[:k].to(c),reduction='sum'))
            score.append(dist.log_prob(raw)[:n].sum())
        return dict(values=values,length=n,ended=ended,meta={'format':'utf8','nbits':8*k},version=int(self.physical_codec.version_counter)),rate,score

    def intent_potential_loss(self,*args,**kwargs):
        raise RuntimeError('Teacher success cannot be a label on private student intention')

    def motor_efference(self,wave):
        values=wave['values'][:int(wave['length'])]
        return self.physical_codec.pack_pairs(values.reshape(-1,2))[0]

    def motor_branch(self,root,intent,wave,n=None,ended=None):
        frames=self.motor_efference(wave)
        neutral=intent;acted=intent
        for j,frame in enumerate(frames):
            pos=frame.new_tensor([[2*j/max(len(frames)-1,1)-1,math.log1p(int(wave['length']))]])
            drive=self.motor_return(frame[None])+self.position_effect(pos)
            # Identical physical evaluation clock in both branches.
            neutral=self.couple_brain(neutral,internal=True,endogenous=root.new_zeros(1,48))[0]
            acted=self.couple_brain(acted,internal=True,endogenous=drive)[0]
        # Physical event ending/interruption outcome has its explicit public
        # boundary, not an imagined successful decoded string.
        end=root.new_tensor([[float(wave['ended']),math.log1p(int(wave['length']))]])
        natural_end=root.new_tensor([[1.,math.log1p(int(wave['length']))]])
        neutral=self.couple_brain(neutral,internal=True,endogenous=root.new_zeros(1,48))[0]
        acted=self.couple_brain(acted,internal=True,endogenous=self.position_effect(end))[0] if len(frames) else neutral
        return acted,neutral

    def whole_risk(self,commit,state):
        # Original commitment is shared by all compared futures. Values
        # estimate a common [0,1] measured failure, including downstream repair.
        x=state[:,120:]*(1+commit[:,120:].tanh())
        return torch.sigmoid(torch.einsum('bixyz,kixyz->bk',x,self.brain_risk)+self.brain_risk_bias)

    def expression_candidate(self,h,slots,*,sample=False):
        intent,world,goal,other=self.form_expression_intent(h)
        signal=self.motor_signal(intent,slots)[0]
        wave,rate,score=self.choose_expression_packet(h,intent,signal,sample=sample)
        acted,baseline=self.motor_branch(h,intent,wave)
        rn=self.whole_risk(h,baseline);ra=self.whole_risk(h,acted)
        return dict(intent=intent,world=world,goal=goal,other=other,signal=signal,
                    ended=bool(wave['ended']),wave=wave,acted=acted,baseline=baseline,
                    natural_risk=rn,action_risk=ra,rate=rate,proposal_score=score)

    def prospective_action_state(self,h,action_directions):
        prospective=h
        for j in range(action_directions.shape[1]):
            prospective=self.couple_brain(prospective,internal=True,endogenous=action_directions[:,j])[0]
        return prospective

    def expression_demonstration_loss(self,h,text,*,intent=None):
        if intent is None:intent=self.form_expression_intent(h)[0]
        data=self.motor_target(text,h);L=data.numel()
        if not L:return intent.sum()*0
        # Empty action is trained by real intervention results, not by
        # forcing a physically empty conditional nonempty proposal.
        slots=(L+physical.HARDWARE-1)//physical.HARDWARE
        z=self.motor_signal(intent,slots)[0]
        cont=z[:,:physical.HARDWARE].flatten();out=z[:,physical.HARDWARE:].flatten().tanh()
        nbytes=len(text.encode('utf8'));m=self.physical_codec.m
        edge=torch.tensor([physical.physical_length(i,m)-1 for i in range(1,nbytes+1)],device=h.device)
        c=cont.index_select(0,edge)
        boundary=torch.nn.functional.softplus(-c[:-1]).sum()+torch.nn.functional.softplus(c[-1])
        return boundary+(out[:L]-data).square().mean()

    def whole_demonstration_coordinates(self,h,text,*,intent=None):
        if intent is None:intent=self.form_expression_intent(h)[0]
        data=self.motor_target(text,h);L=data.numel()
        slots=max(1,(L+physical.HARDWARE-1)//physical.HARDWARE)
        z=self.motor_signal(intent,slots)[0]
        c=z[:,:physical.HARDWARE].flatten();v=z[:,physical.HARDWARE:].flatten().tanh()
        m=self.physical_codec.m;nbytes=0
        while physical.physical_length(nbytes+1,m)<=len(c):nbytes+=1
        edge=torch.tensor([physical.physical_length(i,m)-1 for i in range(1,nbytes+1)],device=h.device)
        boundary=c.index_select(0,edge)
        return dict(data=v[:L],target=data,rate=1+boundary[:-1].sigmoid().cumprod(0).sum(),length=L)

    @staticmethod
    def joint_distinction_loss(records):
        if not records:raise ValueError('no actual teaching records')
        zero=records[0]['rate']*0.;pairs=[];credit=[zero for _ in records]
        for i,a in enumerate(records):
            for j,b in enumerate(records[:i]):
                terms=[];n=min(a['length'],b['length'])
                if n:
                    d=a['target'][:n]-b['target'][:n]
                    if bool((d.detach()!=0).any()):
                        terms.append(((a['data'][:n]-b['data'][:n]-d).square().mean())/(1+d.square().mean()))
                # No contrast with empty proposals: actual no-action risk is
                # separately learned. Length is actual ordered data length.
                if a['length'] and b['length'] and a['length']!=b['length']:
                    sign=1 if a['length']>b['length'] else -1
                    terms.append(torch.nn.functional.softplus(-sign*(a['rate'].log()-b['rate'].log())))
                if terms:
                    v=torch.stack(terms).mean();pairs.append(v);credit[i]=credit[i]+v;credit[j]=credit[j]+v
        if not pairs:return zero,torch.stack(credit)
        return torch.stack(pairs).mean(),torch.stack(credit)*len(records)/len(pairs)

    def measured_expression_loss(self,root,action_state,*,observed_loss):
        # No hypothetical branch labels. Use one measured continuation at a
        # time, including when the actual action was nonintervention.
        y=torch.as_tensor(observed_loss,device=root.device,dtype=root.dtype).reshape(-1,1)
        if not torch.isfinite(y).all() or bool(((y<0)|(y>1)).any()):raise ValueError('need actual loss in [0,1]')
        return (self.whole_risk(root,action_state)-y).square().mean()

    def learn_actual_expression(self,plan,observed_loss,*,prior_loss=None):
        """Whole external outcome loss plus an on-policy score for a free
        physical attempt, if sampled. Prior must be known before that draw.
        A timeout is not silently given a fabricated learner feedback label."""
        cost=torch.as_tensor(observed_loss,device=plan['_state'].device,dtype=plan['_state'].dtype)
        pred=self.measured_expression_loss(plan['_decision'],plan['_state'],observed_loss=observed_loss)
        score=plan['_policy']
        if not score:return pred
        if prior_loss is None:prior_loss=0.
        advantage=(cost-cost.new_tensor(prior_loss)).detach()
        return pred+advantage*torch.stack(score).sum()

    def receive_actual_feedback(self,plan,text,*,sample=False,budget=None):
        """No reset, no teacher action, no unobserved counterfactual. Even the
        final reply of an episode can be sensed and returned to its caller."""
        h=plan['_state']
        if not text:return {'state':h,'finished':torch.zeros(1,device=h.device,dtype=torch.bool),'actions':[]}
        return self.observe_text(h,[text],sample=sample,budget=budget,persistent=plan.get('_persistent',h))

    def learn_from_paired_paths(self,short,long,*,short_loss,long_loss,
                                short_work,long_work,same_visible_history,goal_unchanged):
        """Eq.25/28/29 on matched real-world rollouts, not latent distillation.
        Cases and comparison horizon are fixed by the caller BEFORE feedback.
        No long path containing a later external reply can teach an earlier
        path as if the latter already knew it. No penalty for speech itself."""
        if not same_visible_history or not goal_unchanged or not 0<=short_work<long_work:
            raise ValueError('unmatched histories/goals or no actual saving')
        if short['interrupted'] or long['interrupted']:raise ValueError('not two completed paths')
        k=short['thoughts']
        if not (long['thoughts']>k and all(torch.equal(x.detach(),y.detach()) for x,y in zip(short['_trajectory'],long['_trajectory'][:k+1]))):
            raise ValueError('the short decision must be an actual pre-continuation branch on the long path')
        # Each path is supervised by its OWN actual downstream loss. A
        # matched alternate outcome is only a baseline, never an invented
        # target. Positive advantage for a short sampled action only if its
        # measured behavior warrants it. Compare full task costs separately.
        short_term=self.learn_actual_expression(short,short_loss,prior_loss=long_loss)
        long_term=self.learn_actual_expression(long,long_loss,prior_loss=short_loss)
        adv=self.measured_compute_loss(short['_decision'],immediate_loss=short_loss,
                                       continued_loss=long_loss)
        return short_term+long_term+adv

    def joint_observation_credit(self,episode,*,whole_imitation_loss,actual_loss,prior=None):
        # Augment sparse binary external success by the actually verified
        # demonstration loss at the independently acquired state. Same
        # objective trains shared operators; no teacher choice of gaze.
        value=whole_imitation_loss.detach()+actual_loss
        if prior is None:prior=0.
        if not episode['logp']:return value*0.
        return (value-value.new_tensor(prior))*torch.stack(episode['logp']).sum()

    @staticmethod
    def paired_observation_credit(left,right,*,left_loss,right_loss):
        """Two independently sampled actually observed paths from the SAME
        initial evidence/goal, not a teacher-mandated reading sequence.
        Both outcomes must be scored from actual feedback/demonstration.
        Opposite-path score is an action-independent control variate.
        """
        d=(left_loss-right_loss).detach()
        def score(ep):
            return torch.stack(ep['logp']).sum() if ep['logp'] else d*0
        return .5*d*(score(left)-score(right))

    def measured_compute_loss(self,h,*,immediate_loss,continued_loss,actual_cost=0.):
        # Eq.27: only paired, actually completed continuations of the same
        # goal and evidence. Do not replace unavailable outcomes by zero.
        c=self.brain_continue(self.brain_only_features(h))
        y=c.new_tensor(immediate_loss)-c.new_tensor(continued_loss)-c.new_tensor(actual_cost)
        return (c-y.reshape(-1,1)).square().mean()

    def learn_expression_loss(self,h,teacher_ids,actual_ids,*,semantic_success,actual_stopped,actual_effect_quality=None):
        raise RuntimeError('Use expression_demonstration_loss and measured_expression_loss with the actual committed action state; historical prefix scoring is disabled.')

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

    def communicative_effect(self,state):
        # Two separate externally verifiable questions. Neither "understood"
        # nor "nothing remains to say" is inferred merely from a STOP pulse.
        return torch.einsum('bixyz,kixyz->bk',state[:,120:],self.tensor_expression_effect)+self.expression_effect_bias

    def real_listener_loss(self,plan,feedback,*,understood=None,complete=None):
        """Train only reported listener consequences, plus readings the eye
        actually made. Missing/private outcomes do not become zero labels."""
        z=self.communicative_effect(plan['_state']);terms=[]
        for i,outcome in enumerate((understood,complete)):
            if outcome is not None:
                y=z.new_tensor(float(outcome))
                if not 0<=float(y)<=1:raise ValueError('invalid listener report')
                terms.append(torch.nn.functional.binary_cross_entropy_with_logits(z[0,i],y))
        # Actual sensor measurement loss is learned by verified_acquisition_loss
        # on the very same returned experience, not folded into listener labels.
        if not terms:raise ValueError('no verified or observed outcome; skip this loss')
        return torch.stack(terms).sum()

    def measured_world_loss(self,root,actual_state,*,natural=None,participant=None,own_goal=None,action_effect=None):
        """Physical external outcomes/observed commitments only after their
        real occurrence; unavailable facts are omitted, never zero labels."""
        world,goal=self.world_intent_prediction(root);other=self.predict_participant_intention(root)
        terms=[]
        for prediction,truth in ((world,natural),(goal,own_goal),(other,participant)):
            if truth is not None:
                if truth.shape!=prediction.shape:raise ValueError('actual outcome coordinate mismatch')
                terms.append((prediction-truth.detach()).square().mean())
        if action_effect is not None:
            if actual_state is None:raise ValueError('actual action state is required')
            baseline=self.couple_brain(root,internal=True,endogenous=root.new_zeros(len(root),48))[0]
            estimate=self.predict_actual_action_outcome(actual_state,baseline)
            if estimate.shape!=action_effect.shape:raise ValueError('actual outcome coordinate mismatch')
            terms.append((estimate-action_effect.detach()).square().mean())
        if not terms:raise ValueError('no real world outcome observed')
        return torch.stack(terms).mean()

    def deliberate(self,h,*,compute_limit=16,sample=False):
        if len(h)!=1 or compute_limit<0:raise ValueError('invalid deliberation request')
        policy=[];clock=[];states=[];self.last_numeric_fault=None;self.last_thought_spans=[]
        for steps in range(compute_limit+1):
            adv=self.brain_continue(self.brain_only_features(h)).squeeze()
            go=bool(torch.bernoulli(adv.sigmoid()).item()) if sample else bool(adv.item()>0)
            if sample:policy.append(torch.nn.functional.logsigmoid(adv if go else -adv))
            clock.append(adv);states.append(h)
            if not go or steps==compute_limit:return h,steps,go,policy,clock,states
            span=torch.nn.functional.softplus(self.brain_duration(self.brain_only_features(h)))
            try:
                h=self.think(h,span);self.last_thought_spans.append(span.detach())
            except FloatingPointError as exc:
                self.last_numeric_fault=str(exc)
                return h,steps,True,policy,clock,states

    def forecast_future(self,h,*,compute_limit=16):
        rows=[self.deliberate(row[None],compute_limit=compute_limit) for row in h]
        state=torch.cat([r[0] for r in rows],0)
        return dict(state=state,prediction=self.predict_observation(state),
                    interrupted=[r[2] for r in rows],thoughts=[r[1] for r in rows])

    def future_loss(self,h,actual,*,compute_limit=16):
        result=self.forecast_future(h,compute_limit=compute_limit)
        if any(result['interrupted']):raise ValueError('unfinished forecast; not an autonomous stop')
        if actual.shape!=result['prediction'].shape:raise ValueError('incompatible physical outcome')
        return (result['prediction']-actual.detach()).square().mean()

    def plan_expression(self,h,*,max_actions,compute_limit=16,sample=False,persistent=None,defer_execution=False):
        if len(h)!=1 or max_actions<1 or compute_limit<0:raise ValueError('invalid physical resource limit')
        durable=h if persistent is None else persistent
        h,steps,wants_think,policy,clock,thought_states=self.deliberate(h,compute_limit=compute_limit,sample=sample)
        def interruption(reason):
            return dict(ids=[],text='',stopped=False,intervened=False,transport_valid=True,interrupted=True,
                        thoughts=steps,score=None,numeric_fault=reason,_state=h,_persistent=durable,_decision=h,_policy=policy,_clock=clock,_trajectory=thought_states,_thought_spans=list(self.last_thought_spans))
        if wants_think:return interruption(self.last_numeric_fault)
        try:c=self.expression_candidate(h,max_actions,sample=sample)
        except FloatingPointError as exc:return interruption(str(exc))
        gain=(c['natural_risk']-c['action_risk']).squeeze()
        actual_prob=(gain/(1+gain.detach().square()).sqrt()).sigmoid()
        executes=bool(torch.bernoulli(actual_prob).item()) if sample else bool(gain.detach()>0)
        if sample:
            # This is the only whether-to-intervene choice, based on risk of
            # the actual full proposal. The proposed physical action itself
            # also receives its actual whole-episode policy score.
            policy.extend(c['proposal_score'])
            policy.append(torch.nn.functional.logsigmoid((gain if executes else -gain)/(1+gain.detach().square()).sqrt()))
        wave=c['wave'];state=c['acted'] if executes else c['baseline']
        text='';finished=c['ended'] if executes else True
        # Actual action creates a working state; its persistent storage
        # is itself a decision, not automatic promotion of earlier temporary info.
        msg=self.motor_return(self.motor_efference(wave)[0:1]) if executes and len(self.motor_efference(wave)) else h.new_zeros(1,48)
        write_logit=self.brain_write(torch.cat((self.brain_only_features(state),msg,h.new_zeros(1,1)),-1))
        write=torch.bernoulli(write_logit.sigmoid()).bool() if sample else write_logit>0
        if sample:policy.append(torch.nn.functional.logsigmoid(torch.where(write,write_logit,-write_logit)).squeeze())
        durable=torch.where(write.reshape(1,1,1,1,1),state,durable)
        response=self.communicative_effect(state).sigmoid()[0]
        effect=self.predict_actual_action_outcome(state,c['baseline']) if executes else torch.zeros_like(c['world'])
        plan=dict(ids=[],physical_length=wave['length'] if executes else 0,text=text,stopped=finished,intervened=executes,
                    understood_forecast=float(response[0].detach()),complete_forecast=float(response[1].detach()),
                    transport_valid=None if executes else True,interrupted=bool(executes and not finished),
                    world=c['world'][0].detach().tolist(),goal=c['goal'][0].detach().tolist(),participant=c['other'][0].detach().tolist(),
                    forecast=(c['world']+effect)[0].detach().tolist(),natural_risk=float(c['natural_risk'].detach()),
                    action_risk=float(c['action_risk'].detach()),thoughts=steps,score=float(gain.detach()),
                    extent=float(c['rate'].detach()),persistent_write=bool(write),
                    _state=state,_persistent=durable,_decision=h,_policy=policy,_clock=clock,_trajectory=thought_states,
                    _proposal_wave=wave,_intent=c['intent'],_natural_state=c['baseline'],_proposed_state=c['acted'],_thought_spans=list(self.last_thought_spans))
        return plan if defer_execution else self.execute_expression(plan)

    def execute_expression(self,plan):
        """Commit the one selected physical action. No language search or
        probabilistic decoding occurs in this deterministic physical port."""
        if plan.get('_executed'):raise ValueError('physical action already executed')
        result=dict(plan)
        if result.get('intervened'):
            text,ended,valid,wave=self.transduce_motor(result['_proposal_wave'])
            result.update(text=text,stopped=ended,transport_valid=valid,interrupted=not ended,_actual_wave=wave)
        else:
            result['_actual_wave']=None
        result['_executed']=True
        return result


    def propose_continuous_action(self,h):
        """One unlabelled native physical action direction, not a teacher's
        list of permitted semantic choices. Does not execute any device."""
        intent,world,goal,other=self.form_expression_intent(h)
        drive=self.intent_drive(torch.cat((self.brain_only_features(intent),world,goal,other),-1))
        natural=self.couple_brain(intent,internal=True,endogenous=torch.zeros_like(drive))[0]
        acted=self.couple_brain(intent,internal=True,endogenous=drive)[0]
        r0=self.whole_risk(h,natural);ra=self.whole_risk(h,acted)
        return dict(command=drive,natural_state=natural,prospective_state=acted,
                    natural_risk=r0,action_risk=ra,gain=r0-ra)

    def plan_episode_action(self,*args,**kwargs):
        raise RuntimeError('Historical teacher-supplied action bank is not a current actuator. Use propose_continuous_action.')

    def execute_plan_state(self,h,plan):
        if '_state' not in plan:raise ValueError('pass the actual, unstripped decision record')
        return plan['_state']

    def choose_expression_batch(self,*args,**kwargs):
        raise RuntimeError('No next-character decision surface on the tensor brain')

    def choose_expression(self,*args,**kwargs):
        raise RuntimeError('No next-character decision surface on the tensor brain')

    def read(self,h):
        raise RuntimeError('A tensor brain state is not a next-token distribution. Use plan_expression or motor_signal after forming intent.')

    def forward(self,x,h=None,details=False):
        if x.ndim!=2 or x.shape[1]==0:raise ValueError('expected a physical input packet')
        raise RuntimeError('New tensor model uses observe_text or an explicitly acquired physical packet; old symbol-ID forward is historical only')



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
