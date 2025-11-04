import pandas as pd
import os


def split_csv_by_month(file_path, date_column):
    """
    Reads a large CSV and splits it into two new CSVs:
    1. Jan + Feb data
    2. March data

    Args:
        file_path (str): The full path to the source CSV file.
        date_column (str): The name of the column containing the date (e.g., 'date').
    """

    base_dir = os.path.dirname(file_path)
    base_filename = os.path.basename(file_path).replace('.csv', '')

    print(f"--- Splitting CSV by Month ---")
    print(f"Loading file: {file_path}")

    try:
        df = pd.read_csv(file_path)

        if df.empty:
            print("Error: Source file is empty.")
            return

        if date_column not in df.columns:
            print(f"Error: Date column '{date_column}' not found.")
            return

        print("Source file loaded successfully.")

        # --- Extract Month ---
        # Convert date column (e.g., 20250101) to a string to safely extract month
        # Using string slicing is safer than math
        df['month_str'] = df[date_column].astype(str).str[4:6]

        # Convert to numeric for comparison
        df['month'] = pd.to_numeric(df['month_str'])

        # --- Create Jan/Feb DataFrame ---
        df_jan_feb = df[df['month'].isin([1, 2])].drop(columns=['month_str', 'month'])

        # --- Create March DataFrame ---
        df_march = df[df['month'] == 3].drop(columns=['month_str', 'month'])

        # --- Save New Files ---
        if not df_jan_feb.empty:
            output_jan_feb = os.path.join(base_dir, f"{base_filename}_Jan_Feb.csv")
            df_jan_feb.to_csv(output_jan_feb, index=False)
            print(f"Successfully saved {len(df_jan_feb)} rows to: {output_jan_feb}")
        else:
            print("No Jan/Feb data found.")

        if not df_march.empty:
            output_march = os.path.join(base_dir, f"{base_filename}_March.csv")
            df_march.to_csv(output_march, index=False)
            print(f"Successfully saved {len(df_march)} rows to: {output_march}")
        else:
            print("No March data found.")

    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
    except Exception as e:
        print(f"An error occurred: {e}")


def main():
    """
    Main function to define file paths and run the splitter.
    """
    # --- Configuration ---
    source_file = r"C:\Users\sujit\Downloads\DL1_Current Data.csv"
    date_col = "date"  # The column with 20250101

    split_csv_by_month(file_path=source_file, date_column=date_col)

    print("\nCSV splitting complete.")


if __name__ == "__main__":
    main()

