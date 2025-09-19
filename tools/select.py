import pandas as pd

input_csv = "prosperLoanData.csv"
output_csv = "prosper_selected_baseline.csv"

# 要保留的列（示例）
cols = [
    'Term', 'BorrowerRate', 'BorrowerAPR', 'ProsperScore',
    'DebtToIncomeRatio', 'StatedMonthlyIncome', 'EmploymentStatus',
    'IsBorrowerHomeowner', 'CreditScoreRangeLower', 'InquiriesLast6Months',
    'DelinquenciesLast7Years', 'LoanKey', 'LoanStatus'
]

df = pd.read_csv(input_csv)
# 使用 reindex 保持顺序，若某列不存在则补 NaN（不会抛错）
df_selected = df.reindex(columns=cols)
df_selected.to_csv(output_csv, index=False)
print("保存为：", output_csv)
