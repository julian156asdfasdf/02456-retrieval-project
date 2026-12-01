from src.data_utils.query import Query

def calculateRecall(relevancies: list[bool], query: Query):
    return sum(relevancies) / min(len(relevancies), query.getNumberOfRelevantDocuments())

def calculatePrecision(relevancies: list[bool]):
    return sum(relevancies) / (sum(relevancies)+ (len(relevancies)-sum(relevancies)))

def calculateReciprocalRank(relevancies: list[bool]):
    result = 0
    counter = 0
    for x in range(1,len(relevancies)+1):
        if relevancies[x-1] == True:
            result = 1 / x
            return result

    return 0
            

def Evaluate(relevancies: list[list[bool]], queries: list[Query]):
    assert len(relevancies) == len(queries), 'The number of relevant passages must match the number of queries'
    scores = {'recall': None, 'precision': None, 'mrr': None}
    n_queries = len(queries)
    total_recall = 0
    total_precision = 0
    mmr = 0

    
    for i in range(n_queries):
        total_recall += calculateRecall(relevancies[i], queries[i])
        total_precision += calculatePrecision(relevancies[i])
        mmr += calculateReciprocalRank(relevancies[i])
    
    scores['recall'] = total_recall / n_queries
    scores['precision'] = total_precision / n_queries
    scores['mrr'] = mmr / n_queries


    return scores




#list1 = [True, True, False, False]
#list2 = [False, True, True, False]
#list3 = [False, False, True, True]

#query = Query ( text = "Denmark is cool", id = "q1", relevant_document_ids=["doc1", "doc67", "doc69"])

#print(calculateRecall(list1,query))
#print(calculatePrecision(list1))
#print(calculateReciprocalRank(list3))