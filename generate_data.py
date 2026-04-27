import random

from babel.dates import format_date
from faker import Faker

faker = Faker()
format_list = [
    'short', 'medium', 'long', 'full', 'd MMM YYY', 'd MMMM YYY', 'dd/MM/YY',
    'dd-MM-YY', 'EE d, MMM YYY', 'EEEE d, MMMM YYY',
]

def generate_date():
    format = random.choice(format_list)
    date_obj = faker.date_object()
    formated_date = format_date(date_obj, format=format, locale='en')
    return formated_date, date_obj

def generate_date_data(count, filename):
    with open(filename, 'w', encoding='utf-8') as f:
        for _ in range(count):
            formated_date, date_obj = generate_date()
            f.write(f'{formated_date}\t {date_obj}\n')

def load_date_data(filename):
    with open(filename, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        return [line.strip('\n').split('\t') for line in lines]

if __name__ == '__main__':
    generate_date_data(50000, './data/train.txt')
    generate_date_data(10000, './data/test.txt')