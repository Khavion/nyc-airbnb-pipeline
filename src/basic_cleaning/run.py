#!/usr/bin/env python
"""
Download from W&B the raw dataset and apply some basic data cleaning, exporting the result to a new artifact
"""
import argparse
import logging
import wandb
import pandas as pd


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()

# DO NOT MODIFY
def go(args):

    run = wandb.init(job_type="basic_cleaning", save_code=True)
    run.config.update(args)

    # Download input artifact. This also logs that this run uses this
    # particular version of the artifact.
    logger.info(f"Downloading artifact {args.input_artifact}")
    artifact_local_path = run.use_artifact(args.input_artifact).file()
    df = pd.read_csv(artifact_local_path)
    logger.info(f"Loaded {len(df)} rows")

    # Drop price outliers outside [min_price, max_price]
    min_price = args.min_price
    max_price = args.max_price
    idx = df['price'].between(min_price, max_price)
    df = df[idx].copy()
    logger.info(f"Kept {len(df)} rows with price between {min_price} and {max_price}")

    # Convert last_review to datetime
    df['last_review'] = pd.to_datetime(df['last_review'])
    logger.info("Converted last_review to datetime")

    # Drop listings outside the NYC area (sample2.csv contains some)
    idx = df['longitude'].between(-74.25, -73.50) & df['latitude'].between(40.5, 41.2)
    df = df[idx].copy()
    logger.info(f"Kept {len(df)} rows inside the NYC longitude/latitude boundaries")

    # Save the cleaned data
    df.to_csv('clean_sample.csv', index=False)
    logger.info("Saved clean_sample.csv")

    # log the new data.
    artifact = wandb.Artifact(
     args.output_artifact,
     type=args.output_type,
     description=args.output_description,
 )
    artifact.add_file("clean_sample.csv")
    run.log_artifact(artifact)
    logger.info(f"Logged artifact {args.output_artifact}")


# TODO: In the code below, fill in the data type for each argument. The data type should be str, float or int. 
# TODO: In the code below, fill in a description for each argument. The description should be a string.
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="A very basic data cleaning")
  
    parser.add_argument(
        "--input_artifact", 
        type = str,
        help = 'Fully qualified name of the raw data artifact, e.g. sample.csv:latest',
        required = True
    )

    parser.add_argument(
        "--output_artifact", 
        type = str,
        help = 'Name of the cleaned data artifact to create, e.g. clean_sample.csv',
        required = True
    )

    parser.add_argument(
        "--output_type", 
        type = str,
        help = 'Type of the output artifact, e.g. clean_sample',
        required = True
    )

    parser.add_argument(
        "--output_description", 
        type = str,
        help = 'Description of the output artifact',
        required = True
    )

    parser.add_argument(
        "--min_price", 
        type = float,
        help = 'Minimum nightly price in dollars; cheaper listings are dropped',
        required = True
    )

    parser.add_argument(
        "--max_price",
        type = float,
        help = 'Maximum nightly price in dollars; pricier listings are dropped',
        required = True
    )


    args = parser.parse_args()

    go(args)
