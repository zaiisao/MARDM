from research.direct_denoiser_contact_conditioning.prepare import *
if __name__=='__main__':
    torch.set_num_threads(2);seed(2026122101)
    tr,va,emb,teacher,dep,ae,mu,sd=load_frozen('cuda:0')
    z=prepare(tr,emb,teacher,ae,mu,sd,'cuda:0')
    print('PREPARED',len(z['indices']),flush=True)
