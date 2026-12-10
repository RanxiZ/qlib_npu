"""Offline acceptance for future paired effective L1 dW records; not an operator."""
ROLES=('rnn.weight_ih_l1','rnn.weight_hh_l1')
def validate(records):
    assert set(records)==set(ROLES), 'Missing or extra parameter role'
    ranges=[]
    for role in ROLES:
        row=records[role]
        assert row['shape']==[192,64] and row['rows']==16000
        assert row['row_order']=='time,batch' and row['source_role']==role
        assert row['returned_sha']==row['retained_sha'], 'Output overwritten after other call'
        assert row['returned_sha']==row['independent_reference_sha'], 'Mature reference mismatch'
        assert row['returned_sha']==row['raw_parameter_grad_sha'], 'Wrong effective gradient slot'
        start,end=row['storage_byte_range']; assert start<end
        ranges.append((start,end))
    assert ranges[0][1]<=ranges[1][0] or ranges[1][1]<=ranges[0][0], 'Paired outputs overlap'
    return True

if __name__=='__main__':
    from copy import deepcopy
    a={role:dict(shape=[192,64],rows=16000,row_order='time,batch',source_role=role,
                returned_sha=str(i),retained_sha=str(i),independent_reference_sha=str(i),
                raw_parameter_grad_sha=str(i),storage_byte_range=[i*49152,(i+1)*49152])
       for i,role in enumerate(ROLES)}
    assert validate(a)
    tests=[('overwrite','retained_sha','bad'),('wrong_slot','raw_parameter_grad_sha','bad'),
           ('bad_reference','independent_reference_sha','bad'),('wrong_role','source_role',ROLES[1]),
           ('overlap','storage_byte_range',[49152,98304]),('bad_order','row_order','batch,time')]
    for name,key,value in tests:
        b=deepcopy(a);b[ROLES[0]][key]=value
        try:validate(b)
        except AssertionError:continue
        raise AssertionError('Missed '+name)
    print('7 offline acceptance checks passed; no tensor/device execution')
