aws s3 sync *.zip s3://arcwm-code-us-west-2/yukunhuang/temp/
aws s3 rm s3://arcwm-code-us-west-2/yukunhuang/temp/ --recursive
    
scp IEG-AWS-H200:/efs/yukunhuang/project/causal_video_gen/WorldPulse/outputs/*.zip .
