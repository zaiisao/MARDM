"""Focused CPU contracts. Run with python -m unittest ...test_contracts."""
import unittest
from unittest.mock import patch
import numpy as np
import torch
from models.AE import AE
from models.canonical_objective import shared_objective, generation_regularizers, sequence_mean
from models.foot_contact.geometry import load_support_geometry
from models.foot_contact.prior import ContactMarkovPrior
from models.foot_contact.lengths import contact_prior_for_lengths
from models.foot_contact.semantics import classify_contact_transitions, STICK, SLIDE, FREE
from research.physics_ready_contract.historical_sampling import sample


class Contracts(unittest.TestCase):
    def test_shared_tensor_single_prediction(self):
        z=torch.zeros(1,2,3)
        pred=torch.randn_like(z,requires_grad=True)
        mask=torch.tensor([[True,True,False]])
        valid=torch.tensor([[True,True,True]])
        class Model:
            @staticmethod
            def decoder_time_major(x): return x
        seen=[]
        def decoder(x):
            self.assertIs(x,pred)
            seen.append(x)
            return x.transpose(1,2)
        def regularizer(decoded,**kw):
            self.assertIs(decoded._base,pred)
            return {'height':decoded.square().mean()}
        with patch('models.canonical_objective.shared_prediction',return_value=(pred,mask,valid)) as f, \
             patch('models.canonical_objective.generation_regularizers',side_effect=regularizer):
            loss,terms=shared_objective(Model(),z,None,torch.tensor([3]),None,None,
                decoder=decoder,mean=None,std=None,scales=None,coefficient=.1)
        self.assertEqual(f.call_count,1)
        self.assertIs(terms['predicted'],seen[0])
        self.assertTrue(torch.isfinite(torch.autograd.grad(loss,pred)[0]).all())

    def test_encoder_padding_and_gradient(self):
        torch.manual_seed(4)
        ae=AE(input_width=67,output_emb_width=8,width=8,depth=1).eval()
        x=torch.randn(2,32,67,requires_grad=True)
        a=ae.encode_for_valid_lengths(x,torch.tensor([16,32]))
        b=ae.encode(x[:1,:16])
        torch.testing.assert_close(a[:1,:,:4],b)
        grad=torch.autograd.grad(a[0,:,:4].sum(),x)[0]
        self.assertEqual(float(grad[0,16:].abs().sum()),0)
        self.assertEqual(float(grad[1].abs().sum()),0)
        c=ae.encode_for_valid_lengths(torch.nn.functional.pad(x,(0,0,0,16)),[16,32])
        torch.testing.assert_close(a,c)

    def test_prior_padding_and_sample(self):
        torch.manual_seed(3)
        p=ContactMarkovPrior(text_dim=8,hidden=16,heads=4,layers=1).eval()
        txt=torch.randn(2,8);geo=torch.randn(2,6);side=torch.tensor([0,1])
        a,b=contact_prior_for_lengths(p,txt,geo,side,16,[8,16])
        c,d=p(txt[:1],geo[:1],side[:1],8)
        torch.testing.assert_close(a[:1],c,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(b[:1,:7],d,atol=1e-6,rtol=1e-6)
        u=np.random.default_rng(5).random((1,1,8))
        np.testing.assert_array_equal(sample(a[:1].detach().numpy(),b[:1,:7].detach().numpy(),u),
                                      sample(c.detach().numpy(),d.detach().numpy(),u))
        self.assertTrue(torch.isfinite(torch.autograd.grad(a.sum()+b.sum(),p.init_head.weight)[0]).all())

    def test_sequence_reduction_ignores_padding_and_duration(self):
        values=torch.tensor([[[2.,2.,99.,99.]],[[2.,2.,2.,2.]]],requires_grad=True)
        valid=torch.tensor([[[True,True,False,False]],[[True,True,True,True]]])
        loss=sequence_mean(values,valid)
        self.assertEqual(float(loss),2.)
        grad=torch.autograd.grad(loss,values)[0]
        self.assertEqual(float(grad[0,0,2:].abs().sum()),0.)
        self.assertAlmostEqual(float(grad[0].sum()),float(grad[1].sum()))

    def test_transition_contract_all_pairs(self):
        a,b=torch.meshgrid(torch.arange(7),torch.arange(7),indexing='ij')
        x=classify_contact_transitions(a,b)
        self.assertEqual(int((x==STICK).sum()),3)
        self.assertEqual(int((x==SLIDE).sum()),9)
        self.assertEqual(int((x==FREE).sum()),37)

    def test_regularizer_state_and_penetration(self):
        # Translate the whole foot horizontally while holding height/pitch fixed.
        anat=load_support_geometry()
        geo=torch.tensor([anat[s]['mean'] for s in ('left','right')]).reshape(1,12)
        sc=dict(contact_height_sd=.02,flat_pitch_sd=.1,stick_speed_sd=.1)
        speed=torch.tensor(.03,requires_grad=True)
        down=torch.tensor(0.,requires_grad=True)
        w=torch.zeros(1,4,22,3)
        w[:,:,7:9,1]=.2;w[:,:,10:12,1]=.2
        w[:,:,10:12,0]=.2
        shift=torch.arange(4)*speed
        w[:,:,:,0]=w[:,:,:,0]+shift[None,:,None]
        vertical=torch.zeros_like(w);vertical[:,:,:,1]=1
        dec=torch.zeros(1,4,67)
        def terms(state):
            with patch('models.canonical_objective.recover_from_ric',return_value=w+down*vertical):
                return generation_regularizers(dec,lengths=torch.tensor([4]),mean=0,std=1,
                    geometry=geo,states=torch.full((1,2,4),state),scales=sc)
        self.assertEqual(float(terms(0)['height']),0.)
        self.assertEqual(float(terms(2)['velocity']),0.)
        self.assertEqual(float(terms(0)['velocity']),0.)
        self.assertGreater(float(terms(1)['velocity']),0.)
        self.assertEqual(float(terms(0)['penetration']),0.)
        down.data.fill_(-.5)
        v=terms(0)['penetration']
        self.assertGreater(float(v),0.)
        self.assertLess(float(torch.autograd.grad(v,down)[0]),0.)


if __name__=='__main__': unittest.main()
