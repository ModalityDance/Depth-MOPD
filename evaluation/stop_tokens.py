"""Resolve end markers without treating an unknown marker's first subtoken as EOS."""


def special_stop_token_ids(tokenizer):
    vocabulary = tokenizer.get_vocab()
    result = []
    for marker in ('<|im_end|>', '<|endoftext|>', '<|end_of_text|>'):
        encoded = tokenizer.encode(marker, add_special_tokens=False)
        if len(encoded) == 1 and vocabulary.get(marker) == encoded[0] and encoded[0] not in result:
            result.append(encoded[0])
    return result
