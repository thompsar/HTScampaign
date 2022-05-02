def build_query(columns, conditions, logic='and'):
    """
    Returns a query string for the pandas query function.
    columns: list of dataframe columns to filter with
    conditions: list of values on which to filter each column

    Example:
    for conditions, group in df.groupby(columns):
        query_string = build_query(columns, conditions)
        df.loc[df.query(query_string).index, 'New Column'] = values
    """
    logic = ' '+logic+' '
    # test conditions to see if they should be passed as strict string or not,
    # needed for mixtures of str and float
    subsets = [f"{i} == '{j}'" if isinstance(j, str) else f"{i} == {j}" for i, j in zip(columns, conditions)]
    query_string = logic.join(subsets)
    return query_string
