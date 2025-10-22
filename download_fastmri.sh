#!/usr/bin/env bash
set -euo pipefail

# FastMRI bulk downloader (curl with resume & retries)
# Usage: bash download_fastmri.sh

curl_dl() {
  local url="$1"
  local out="$2"
  echo "==> Downloading: $out"
  curl -C - -L --fail --show-error --retry 5 --retry-delay 5 \
       --output "$out" "$url"
}

# ---------------------------
# Knee MRI (single/multicoil)
# ---------------------------
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_singlecoil_train.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=S27DPrW9a48DfdLVYp25VKEDPkQ%3D&Expires=1764058494" "knee_singlecoil_train.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_singlecoil_val.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=N8efU11Nw%2FKM2wV1HbAWFkK89nU%3D&Expires=1764058494" "knee_singlecoil_val.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_singlecoil_test.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=v494ivjz8WWGVvT3zr0J%2FFiAu5Y%3D&Expires=1764058494" "knee_singlecoil_test_v2.tar.xz"

curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_multicoil_train_batch_0.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=LUanmRUkCuLtw8mRsvGXK%2BHCw8s%3D&Expires=1764058494" "knee_multicoil_train_batch_0.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_multicoil_train_batch_1.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=liFFxGKQ4puad2LC9eo5kFp5F6w%3D&Expires=1764058494" "knee_multicoil_train_batch_1.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_multicoil_train_batch_2.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=AMlsy5bOPOC8MPSUcegl3aPW3Po%3D&Expires=1764058494" "knee_multicoil_train_batch_2.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_multicoil_train_batch_3.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=z8zezyXOJHopwbW3rGJF9zSD%2Ffg%3D&Expires=1764058494" "knee_multicoil_train_batch_3.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_multicoil_train_batch_4.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=rnstX39ocAKOsK4kOEZc3NbHZ9o%3D&Expires=1764058494" "knee_multicoil_train_batch_4.tar.xz"

curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_multicoil_val.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=gihRSgJINEwwXHUV3UbmKSBWHOE%3D&Expires=1764058494" "knee_multicoil_val.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_multicoil_test.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=FurQ6oNq9ZT34Pyov%2BuEqJDy2Hs%3D&Expires=1764058494" "knee_multicoil_test.tar.xz"

curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_DICOMs_batch1.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=QqJIAidgihLGl4Oiz2oGtlJr6NE%3D&Expires=1764058494" "knee_DICOMs_batch1.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/knee_DICOMs_batch2.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=8vZZwrtDOS3HRmh9YAn4KxNBYTc%3D&Expires=1764058494" "knee_DICOMs_batch2.tar.xz"


echo "All downloads completed."



# ---------------------------
# Brain MRI (multicoil)
# ---------------------------
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_train_batch_0.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=dBL0QVikHJXmd2r9gzgiIi0xbXo%3D&Expires=1764058494" "brain_multicoil_train_batch_0.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_train_batch_1.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=6rRUU4yyZlEUOviqcIgHggQo4vI%3D&Expires=1764058494" "brain_multicoil_train_batch_1.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_train_batch_2.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=3w5uXgv4vvqsJ1%2FQ38ZWtoIpT6w%3D&Expires=1764058494" "brain_multicoil_train_batch_2.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_train_batch_3.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=YQy%2Bl9nkMk74rz%2FaE5MCwbxqrLs%3D&Expires=1764058494" "brain_multicoil_train_batch_3.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_train_batch_4.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=R69YL3nJsHn03dXf6wa55KPDEtk%3D&Expires=1764058494" "brain_multicoil_train_batch_4.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_train_batch_5.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=ysEuHwlhwcpIj2FvK1CX24oJkic%3D&Expires=1764058494" "brain_multicoil_train_batch_5.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_train_batch_6.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=PelEa6SVa%2Bk6rUnY%2FYIMCin%2FlvU%3D&Expires=1764058494" "brain_multicoil_train_batch_6.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_train_batch_7.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=VVd6yrOsiW8vaiyO5kLeFdV1k5k%3D&Expires=1764058494" "brain_multicoil_train_batch_7.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_train_batch_8.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=bELAoQyevs%2FiOIk0lLQr%2BQ2cMRY%3D&Expires=1764058494" "brain_multicoil_train_batch_8.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_train_batch_9.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=WTfbe5VIGEiS3NOUzCU7yiXI0BE%3D&Expires=1764058494" "brain_multicoil_train_batch_9.tar.xz"

curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_val_batch_0.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=G%2BobaVCK3%2BbJ1MSW0GhH9R802N8%3D&Expires=1764058494" "brain_multicoil_val_batch_0.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_val_batch_1.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=3kjgvpOa2eGc7Id7STZbHTpZJL4%3D&Expires=1764058494" "brain_multicoil_val_batch_1.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_val_batch_2.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=t7issUrejligAHjDyPz8UI0in3U%3D&Expires=1764058494" "brain_multicoil_val_batch_2.tar.xz"

curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_test_batch_0.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=cqCO8r5JaPXM6ey7AA0ZCZm2W34%3D&Expires=1764058494" "brain_multicoil_test_batch_0.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_test_batch_1.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=siWibJ6rwNpPnwk9WqAjch%2FUlqk%3D&Expires=1764058494" "brain_multicoil_test_batch_1.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_test_batch_2.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=gTZ8TX1EWkmvO18QFf5gdnq6drk%3D&Expires=1764058494" "brain_multicoil_test_batch_2.tar.xz"

curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_test_full_batch_0.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=wXUCUM0qBl6AdBr%2FrQUyHU04Adw%3D&Expires=1764058494" "brain_multicoil_test_full_batch_0.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_test_full_batch_1.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=uy4jWrSjVhO4TqGZutwjnGzXCow%3D&Expires=1764058494" "brain_multicoil_test_full_batch_1.tar.xz"
curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_multicoil_test_full_batch_2.tar.xz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=jMD%2Be6UlZdb%2BDqcVCzAbVwN6JzU%3D&Expires=1764058494" "brain_multicoil_test_full_batch_2.tar.xz"

curl_dl "https://fastmri-dataset.s3.amazonaws.com/v2.0/brain_fastMRI_DICOM.tar.gz?AWSAccessKeyId=AKIAJM2LEZ67Y2JL3KRA&Signature=N27mT9LonfWOskEE7kDfU5eR3p4%3D&Expires=1764058494" "brain_fastMRI_DICOM.tar.gz"

echo "All downloads completed."


