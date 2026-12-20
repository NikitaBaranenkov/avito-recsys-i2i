from common import *
mode,*args=sys.argv[1:]
if mode=='preflight':
    import accept
    accept.tests()
    accept.prior()
    accept.oof()
elif mode=='smoke':
    import accept
    accept.smoke()
elif mode=='hash':
    for n,h in read(src/'input5.json').items():check(sha(src/n)==h,n)
elif mode in ('snapshot','blocks'):
    import live
    d=int(args[0])
    if mode=='snapshot':live.snapshot(d)
    else:list(live.blocks(d))
elif mode in ('manifest','historical','fit'):
    import fit
    if mode=='fit':
        if args[0]=='RA1P':
            try:fit.train_net()
            except ValueError as e:
                if str(e)!='AMP unstable':raise
                if os.environ.get('FP32')=='1':raise
                os.environ['FP32']='1'
                os.execv(sys.executable,[sys.executable,'-Bu',*sys.argv])
        else:fit.fit(args[0])
    else:getattr(fit,mode)(int(args[0]))
elif mode in ('score','repeat','stream'):
    import score
    score.score(args,mode=='repeat',mode=='stream')
elif mode in ('report','verify'):
    import verify
    verify.report(args,mode=='verify')
else:raise ValueError(mode)
