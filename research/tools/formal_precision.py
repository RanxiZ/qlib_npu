# -*- coding: utf-8 -*-
"""Official decimal-prefix scoring. Historical half-even scorecards are not formal."""
from decimal import Decimal, ROUND_DOWN, InvalidOperation, localcontext

DIGITS = (4, 5, 6, 7, 8)

def number(value):
    if value is None:
        return None
    try:
        x = Decimal(str(value))
        return x if x.is_finite() else None
    except (InvalidOperation, ValueError):
        return None

def token(value, n):
    x = number(value)
    if x is None:
        return None
    with localcontext() as ctx:
        ctx.prec = max(60, len(x.as_tuple().digits) + abs(x.adjusted()) + n + 8)
        return format(x.quantize(Decimal(1).scaleb(-n), rounding=ROUND_DOWN), 'f')

def aligned(a, b, n):
    a, b = token(a, n), token(b, n)
    return None if a is None or b is None else a == b

def target(reference, n):
    x = number(reference)
    if x is None:
        return None
    q = Decimal(token(x, n)); u = Decimal(1).scaleb(-n)
    negative = x.is_signed()
    lo, hi = (q-u, q) if negative else (q, q+u)
    return dict(lower=str(lo), upper=str(hi), lower_closed=not negative,
                upper_closed=negative, negative=negative, token=token(x,n))

def metric(value, reference):
    x,y = number(value),number(reference)
    if x is None or y is None:
        return dict(raw=value, reference=reference, status='INVALID_OR_MISSING', passes={n:None for n in DIGITS})
    out=dict(raw=str(value),reference=str(reference),status='VALID',signed=str(x-y),absolute=str(abs(x-y)),relative=str(abs((x-y)/y)) if y else None,passes={},targets={})
    for n in DIGITS:
        t=target(y,n);lo,hi=Decimal(t['lower']),Decimal(t['upper'])
        distance=max(Decimal(0),lo-x,x-hi)
        passed=aligned(x,y,n)
        t.update(distance=str(distance),sign_match=x.is_signed()==y.is_signed(),at_excluded_boundary=(x==lo and not t['lower_closed']) or (x==hi and not t['upper_closed']),margin=str(min(x-lo,hi-x)) if passed else None)
        out['passes'][n]=passed;out['targets'][n]=t
    return out

def interval_status(a,b,n,half_width=Decimal('.0000005')):
    """Closed over-approximation of %.6f round-to-nearest log bins.
    Endpoint ties deliberately retained; ambiguous boundary => UNKNOWN.
    """
    a,b=number(a),number(b)
    if a is None or b is None:
        return 'UNKNOWN'
    al,ah=a-half_width,a+half_width;bl,bh=b-half_width,b+half_width
    if token(al,n)==token(ah,n)==token(bl,n)==token(bh,n):
        return 'PASS'
    aa,az=Decimal(token(al,n)),Decimal(token(ah,n));bb,bz=Decimal(token(bl,n)),Decimal(token(bh,n))
    if az<bb or bz<aa:
        return 'FAIL'
    return 'UNKNOWN'

def mse(left,right,column):
    if left is None or right is None or len(left)!=len(right):
        return dict(status='INSUFFICIENT_RECORDS',counts={n:dict(PASS=0,FAIL=0,UNKNOWN=None) for n in DIGITS})
    rows=[];counts={n:dict(PASS=0,FAIL=0,UNKNOWN=0) for n in DIGITS}
    for i,(a,b) in enumerate(zip(left,right)):
        x,y=number(a[column]),number(b[column]);states={n:interval_status(x,y,n) if n<=6 else 'UNKNOWN' for n in DIGITS}
        for n,status in states.items(): counts[n][status]+=1
        details={}
        for n in DIGITS:
            if x is None or y is None or n>6:
                details[n]=None
                continue
            h=Decimal('.0000005');xl,xh=x-h,x+h;yl,yh=y-h,y+h
            rl,rh=token(yl,n),token(yh,n)
            t=target(y,n) if rl==rh else None
            if t:
                lo,hi=Decimal(t['lower']),Decimal(t['upper'])
                dist=lambda z:max(Decimal(0),lo-z,z-hi)
                lower=Decimal(0) if xl<=hi and xh>=lo else min(dist(xl),dist(xh))
                t['candidate_possible_distance_range']=[str(lower),str(max(dist(xl),dist(xh)))]
            details[n]=dict(candidate_possible=[str(xl),str(xh)],reference_possible=[str(yl),str(yh)],reference_possible_tokens=[rl,rh],certain_reference_bin=t)
        rows.append(dict(epoch=i,candidate_log=str(x) if x is not None else None,reference_log=str(y) if y is not None else None,signed_log_error=str(x-y) if x is not None and y is not None else None,point_passes={n:aligned(x,y,n) if n<=6 else None for n in DIGITS},status=states,interval_evidence=details))
    errors=[abs(Decimal(x['signed_log_error'])) for x in rows if x['signed_log_error'] is not None]
    maximum=max(errors) if errors else None
    return dict(status='ROUNDED_LOG_INTERVALS',counts=counts,rows=rows,max_logged_error=str(maximum) if maximum is not None else None,true_error_upper_bound=str(maximum+2*Decimal('.0000005')) if maximum is not None else None,unrounded='UNKNOWN',log_half_width='0.0000005')
