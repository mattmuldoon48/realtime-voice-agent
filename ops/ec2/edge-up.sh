#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1 AWS_PAGER=""
field() {
  aws cloudformation describe-stacks --stack-name VoiceDemoHost --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue | [0]" --output text
}
for i in {1..48}; do
  state=$(aws cloudformation describe-stacks --stack-name VoiceDemoHost --query 'Stacks[0].StackStatus' --output text)
  case "$state" in
    CREATE_COMPLETE|UPDATE_COMPLETE) break ;;
    CREATE_IN_PROGRESS|UPDATE_IN_PROGRESS) sleep 5 ;;
    *) echo "$state"; exit 1 ;;
  esac
done
instance=$(field Instance)
dns=$(field PrivateDns)
[[ "$instance" == i-* && "$dns" == *.internal ]]
aws cloudformation create-stack --stack-name VoiceDemoEdge --template-body file://edge.yml --parameters ParameterKey=InstanceId,ParameterValue="$instance" ParameterKey=PrivateDns,ParameterValue="$dns" --tags Key=Project,Value=realtime-voice-agent --query 'StackId!=null'
