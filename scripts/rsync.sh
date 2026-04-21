rsync -av \
  --exclude='node_modules/' \
  --exclude='.git/' \
  --exclude='*.log' \
  --exclude='tmp/' \
  /src/ /dst/